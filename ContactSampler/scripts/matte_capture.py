# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
Transparent-background video capture for the contact-gathering play_* scripts.

Drop-in render side-car: it does NOT touch spawning, contact logging or episode logic.
It only (a) replaces the ground's visual with a matte shadow-catcher that is invisible to
secondary rays (the collider is untouched), (b) takes every light out of the primary ray
so empty space stays alpha=0, (c) boxes each env in matte occluder panels so neighbouring
envs are held out of the shot, (d) renders each env through ONE camera parked at a fixed
pose in that env's OBJECT frame, and (e) writes an RGBA PNG sequence per env.

Because the camera is placed in the object's own frame (position AND yaw), every env's
footage frames the object identically -- same face, same distance, same height -- so the
only thing that differs between the clips is what the robot does around it. It is
re-placed when the object respawns (`place_cameras()` from the play script's reset
branch), not every frame, unless --cam_track.

Renderer: path tracing (--cap_renderer pt) or RTX Real-Time (--cap_renderer rt). Both deliver
alpha through the replicator annotator, but Real-Time only with two conditions (measured with
utils/rt_matte_probe.py): anti-aliasing must be DLAA / DLSS / off -- FXAA and TAA stamp alpha=1
over the whole frame, and FXAA is what rep.settings.set_render_rtx_realtime() picks by default --
and matte prims must NOT carry invisibleToSecondaryRays, which makes a matte surface render
solid in Real-Time. The matte / alpha carb settings are the ones verified for
utils/thesis_visualization.py --mode obb_viz, plus /app/captureFrame/setAlphaTo1=False.

Usage from a play script:

    # before AppLauncher:
    matte_capture.add_args(parser)
    ...
    if args_cli.record:
        args_cli.enable_cameras = True

    # after the env is built:
    cap = matte_capture.MatteCapture(env, args_cli, obj_obb)
    cap.place_cameras()                       # once, after the initial spawn
    ...
    cap.maybe_capture()                       # once per env.step()
    if reset_mask.any():
        ...
        cap.place_cameras(ids)                # re-frame the envs that just respawned
    cap.close()
"""

from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(_p for _p in _pl.Path(__file__).resolve().parents if (_p / "project_config.json").exists())))
from synreach_config import cfg
import json
import math
import os
import shutil
import time as _time
from concurrent.futures import ThreadPoolExecutor

import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def add_args(parser):
    """Adds the capture flags to a play script's argparse parser (all `--` prefixed, all
    inert unless --record is passed)."""
    g = parser.add_argument_group("matte capture (transparent-background video)")
    g.add_argument("--record", action="store_true", default=False,
                   help="Enable the transparent-background capture: matte ground, one camera per env "
                        "placed in that env's object frame, RGBA PNG sequence per env. Implies "
                        "--enable_cameras, and suppresses the end-of-run contact-log parse handoff "
                        "(a capture run is not a data-gathering run).")
    g.add_argument("--record_dir", type=str, default=None,
                   help="Output directory; per-env subdirs env0/ .. envN/ of frame_%%06d.png are written "
                        "under it. Default: <repo>/presentation_render/<script>_<object>_<timestamp>/.")
    # NB the cap_ prefix is load-bearing: AppLauncher forwards any parsed arg whose name matches
    # a SimulationApp launcher-config key (width, height, renderer, ...) straight into the Kit
    # app config, so plain --width/--height/--renderer would silently resize the offscreen
    # viewport and hand Kit an invalid renderer name instead of configuring the capture.
    g.add_argument("--cap_width", type=int, default=2560, help="Capture width in px (per env).")
    g.add_argument("--cap_height", type=int, default=1440, help="Capture height in px (per env).")
    g.add_argument("--video_fps", type=float, default=24.0,
                   help="Target output frame rate. Frames are taken on a sim-TIME accumulator, not a "
                        "fixed step count, so rates that do not divide the env step rate still come out "
                        "at the right speed: at the env's 60 Hz step rate a 24 fps frame is due every "
                        "2.5 steps, so frames land alternately 2 and 3 steps apart (average exactly 24). "
                        "--capture_every forces a fixed step count instead.")
    g.add_argument("--capture_every", type=int, default=None,
                   help="Capture one frame every N env steps, overriding the --video_fps accumulator. "
                        "Use when you want a perfectly even cadence and can accept the resulting fps "
                        "(e.g. 2 -> 30 fps at a 60 Hz env step rate).")
    g.add_argument("--max_frames", type=int, default=0,
                   help="Stop the run after this many captured frames (0 = no limit, run to "
                        "--contacts_to_generate as usual).")
    g.add_argument("--record_envs", type=int, nargs="*", default=None,
                   help="Which env indices to film (default: all of them).")
    g.add_argument("--sort_by_contact", action="store_true", default=False,
                   help="Split the footage into one clip per EPISODE instead of one long sequence per env. "
                        "Frames are staged per episode, and when the play script respawns an env the "
                        "clip is filed under contacts/<body_part>/env<i>_ep<k>/ if the episode ended on a "
                        "logged contact, and deleted otherwise (timeout / stall). <body_part> is the "
                        "logged contact's primary sensor, the same one the CONTACTLOG entry is named "
                        "after; every part touching at that moment is listed in the clip's meta.json. "
                        "Requires the play script to call end_episodes() on reset.")
    g.add_argument("--keep_no_contact", action="store_true", default=False,
                   help="With --sort_by_contact: keep clips of episodes that ended WITHOUT a contact, under "
                        "no_contact/<reason>/, instead of deleting them.")
    g.add_argument("--cap_renderer", type=str, default="pt", choices=("pt", "rt"),
                   help="'pt' = path traced (cleanest shadows, slow). 'rt' = RTX Real-Time (much faster, "
                        "also transparent with a caught shadow, as long as --cap_aa is not fxaa/taa).")
    g.add_argument("--cap_aa", type=str, default="dlaa", choices=("dlaa", "dlss", "off", "fxaa", "taa"),
                   help="'rt' only: anti-aliasing. dlaa/dlss/off deliver alpha; fxaa and taa overwrite "
                        "alpha with 1 across the whole frame (opaque output). dlaa = DLSS at native "
                        "resolution. dlaa/dlss are temporal, which is why 'rt' settles several passes "
                        "per frame after the camera jumps to the next env.")
    g.add_argument("--settle_frames", type=int, default=0,
                   help="Render passes per captured frame. 0 = auto: ceil(spp / spp_per_frame) + 6 in "
                        "'pt' (enough passes to reach the accumulation cap, since a moving scene "
                        "restarts accumulation every frame), 2 in 'rt'.")
    g.add_argument("--spp", type=int, default=32,
                   help="'pt' only: total accumulated samples per pixel per frame. With the OptiX "
                        "denoiser on, 32 is usually clean enough for motion; raise for hero shots.")
    g.add_argument("--spp_per_frame", type=int, default=8, help="'pt' only: samples per render pass.")
    g.add_argument("--firefly_clamp", type=float, default=50.0,
                   help="'pt' only: per-sample radiance clamp that kills coloured speckle.")
    g.add_argument("--max_samples_per_launch", type=int, default=65536,
                   help="'pt' only: /rtx/pathtracing/maxSamplesPerLaunch. Too high OOMs VRAM, too low "
                        "exhausts the descriptor pool ('Unable to allocate descriptor sets' / 'Failed to "
                        "allocate ParameterBlock resources', after which get_data() returns empty "
                        "buffers). The launch count is roughly pixels x spp_per_frame / this, so it has "
                        "to grow with resolution: 256 means ~29k launches at 720p and the render never "
                        "completes. 65536 is measured clean at 720p and 1440p.")

    # ── camera placement, all in the OBJECT's frame so every env frames identically ──
    # Defaults lifted from visualizations/contact_pts_meramec.usd's /World/Camera, expressed
    # relative to that scene's Bevo chair (root at (0.278, -0.1, 0), yaw 171 deg; the Group
    # xform above it is identity): azimuth -124.0 deg in the chair's frame, elevation 4.53 deg,
    # 18.15 mm lens. Only the DISTANCE departs from it -- see --cam_dist.
    g.add_argument("--cam_az_deg", type=float, default=-124.0,
                   help="Camera azimuth in the OBJECT's yaw frame (deg). 0 = straight off the object's "
                        "+X face; positive is counter-clockwise seen from above. -124 is the angle "
                        "contact_pts_meramec.usd's camera sits at relative to its chair.")
    g.add_argument("--cam_el_deg", type=float, default=4.5,
                   help="Camera elevation above the object's base plane (deg). 4.5 is meramec's near "
                        "eye-level angle.")
    g.add_argument("--cam_dist", type=float, default=4.5,
                   help="Camera distance (m) from the object's OBB centroid. Panned out from meramec's "
                        "own 2.707 m: that framing was built around a chair plus a point cloud, and an "
                        "18 mm lens at 2.7 m covers only ~1.76 m vertically, which crops a 1.8 m H1. "
                        "4.5 m covers ~2.9 m -- robot head in frame with headroom, subject still large.")
    g.add_argument("--cam_look_z", type=float, default=None,
                   help="Height (m above the ground) the camera aims at. Default: max(0.9 m, 0.6 x the "
                        "object's height). meramec aimed at 0.646 m, but that shot had no robot in it; "
                        "aiming that low here spends the frame on floor and crops the robot's head.")
    g.add_argument("--cam_focal", type=float, default=18.147562,
                   help="Camera focal length (mm, 35mm-equivalent sensor). meramec's lens: 60 deg "
                        "horizontal FOV.")
    g.add_argument("--cam_track", action="store_true", default=False,
                   help="Re-place the cameras EVERY captured frame instead of only on respawn, so the "
                        "shot follows an object the robot has shoved. Off by default: a static camera "
                        "reads better and the object-frame placement is meant to be the shot.")
    g.add_argument("--cam_robot_max_deg", type=float, default=90.0,
                   help="Keep the robot in view: an object spawn is redrawn while the robot's root "
                        "sits more than this many degrees away from the camera, measured (top-down) "
                        "around the object's OBB centroid. 90 = the robot is always on the camera's "
                        "half of the object, never behind it; lower it to push the robot further "
                        "toward the camera side. >= 180 disables. Spawn-time only: a robot that "
                        "walks/drives behind the object later is not prevented.")

    g.add_argument("--robot_screen_deg", type=float, nargs="+", default=None, metavar="DEG",
                   help="Instead of --cam_robot_max_deg's 'robot on the camera's half' filter, redraw "
                        "spawns until the robot's START position sits in this direction from the object "
                        "AS SEEN THROUGH THE CAMERA: 0 = in front (between object and camera), 90 = left, "
                        "180 = rear (behind the object), 270 / -90 = right. Measured top-down at the "
                        "object's OBB centroid. One value: that direction +/- --robot_screen_tol_deg "
                        "(e.g. 135 = rear-left). Two values FROM TO: any direction sweeping front->left->"
                        "rear->right from FROM to TO, wrapping past 360 (e.g. 135 225 = rear-left through "
                        "straight behind to rear-right).")
    g.add_argument("--robot_screen_tol_deg", type=float, default=20.0,
                   help="Tolerance (deg) for a single --robot_screen_deg value.")

    # ── lighting (needed for the matte floor to have a shadow to catch) ──
    g.add_argument("--dome_intensity", type=float, default=700.0,
                   help="Ambient dome fill. The dome is taken out of the primary ray so it never paints "
                        "a backdrop into the alpha channel.")
    g.add_argument("--key_intensity", type=float, default=3000.0,
                   help="Directional key light that casts the caught shadow. 0 disables it (flat ambient, "
                        "no shadow).")
    g.add_argument("--key_el_deg", type=float, default=50.0, help="Key light elevation (deg).")
    g.add_argument("--key_az_deg", type=float, default=-60.0,
                   help="Key light azimuth in the OBJECT frame (deg), so the shadow falls the same way in "
                        "every env's shot.")
    g.add_argument("--key_angle_deg", type=float, default=2.0,
                   help="Angular diameter of the key light (deg): larger = softer shadow edge.")
    g.add_argument("--env_panels", dest="env_panels", action="store_true", default=True,
                   help="Erect matte occluder panels around each filmed env (default on). A matte "
                        "object is invisible to the camera but still HOLDS OUT whatever is behind it, "
                        "so these walls hide the neighbouring envs' robots and objects without putting "
                        "any visible geometry in the shot -- the pixels they cover just read as "
                        "background (alpha 0).")
    g.add_argument("--no_env_panels", dest="env_panels", action="store_false",
                   help="Disable the matte occluder panels.")
    g.add_argument("--panel_dist", type=float, default=None,
                   help="Half-width (m) of the matte panel box around each env origin. MUST enclose "
                        "the camera: a camera outside its own box looks through the near wall and the "
                        "whole shot -- robot and object included -- is held out to alpha 0. Default: "
                        "--cam_dist + 3 m (the object centroid sits up to ~1.5 m off the env origin, "
                        "plus margin).")
    g.add_argument("--panel_height", type=float, default=2.5,
                   help="Height (m) of the matte occluder panels. Enough while the camera sits BELOW "
                        "the wall top: every sight line then clears the wall only while climbing, so "
                        "nothing lower than the wall behind it can show. A camera raised above the top "
                        "(higher --cam_el_deg / --cam_look_z) can see over it.")
    g.add_argument("--floor_size", type=float, default=400.0,
                   help="Side length (m) of the matte shadow-catcher quad that replaces the visible "
                        "ground. Only has to span the envs; past its edge rays hit nothing, which is "
                        "transparent either way.")
    g.add_argument("--floor_z", type=float, default=0.001,
                   help="Height (m) of the matte quad, a hair above the (hidden) ground collider so the "
                        "two never z-fight for the shadow.")
    g.add_argument("--alpha_floor", type=int, default=4,
                   help="Alpha noise floor (0-255) removed from every frame: alpha is remapped "
                        "(a - floor) * 255 / (255 - floor), clipped at 0. The path tracer's denoiser "
                        "leaves ~40%% of the empty background at alpha 1-5, a blotchy haze that changes "
                        "every frame and shimmers in video. A smooth remap rather than a hard cut keeps "
                        "the soft shadow falloff intact. 0 disables.")
    g.add_argument("--png_workers", type=int, default=6,
                   help="Threads encoding PNGs in the background so the sim is not blocked on disk.")
    return parser


# ──────────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────────

def _yaw_from_quat(q: np.ndarray) -> np.ndarray:
    """(N, 4) wxyz -> (N,) yaw about +Z."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _look_at_quat(eye, target, Gf):
    """USD orientation quaternion for a camera at `eye` looking at `target` (-Z forward, +Y up)."""
    fwd = (target - eye).GetNormalized()
    up = Gf.Vec3d(0, 0, 1)
    if abs(Gf.Dot(fwd, up)) > 0.999:          # looking straight up/down: pick a different up
        up = Gf.Vec3d(0, 1, 0)
    right = Gf.Cross(fwd, up).GetNormalized()
    up2 = Gf.Cross(right, fwd).GetNormalized()
    R = Gf.Matrix3d(right[0], right[1], right[2],
                    up2[0], up2[1], up2[2],
                    -fwd[0], -fwd[1], -fwd[2])
    # Double precision throughout: the light prims IsaacLab spawns already carry a `quatd`
    # xformOp:orient, and re-adding the same op at float precision is a USD type error.
    return R.ExtractRotation().GetQuat()


def contact_parts_from_logger(capture, logger, envs_logged) -> dict:
    """{env_id: [touching body parts, primary first]} for the envs `logger.step()` just logged,
    as MatteCapture.end_episodes() wants it. Empty unless --sort_by_contact is on.

    Call right after logger.step() and BEFORE logger.reset_idx(): the logged touch sits in the
    oldest history slot, which the reset wipes. Primary part = first touching sensor, the same
    rule ContactLogger uses to name the CONTACTLOG entry."""
    if not (capture.enabled and capture.sort_by_contact):
        return {}
    envs_logged = envs_logged.reshape(-1)
    if not envs_logged.any():
        return {}
    pos_old = logger.contact_pos_history[:, -1]                                   # (N, S, F, 3)
    n = pos_old.shape[0]
    touching = ~pos_old.isnan().reshape(n, pos_old.shape[1], -1).all(dim=-1)
    touching &= logger.active_sensor_mask.to(pos_old.device)
    parts = {env_i: [logger.part_names[s_i] for s_i in touching[env_i].nonzero(as_tuple=True)[0].tolist()]
             for env_i in envs_logged.nonzero(as_tuple=True)[0].tolist()}
    # Contact-point displacement of the same logged touch, filed into the clip's meta.json by
    # end_episodes(). Best effort: a failure here only drops the field, never the capture.
    try:
        capture._ep_displacement.update(
            logger.logged_displacements([i for i in parts if i in capture._ep_idx]))
    except Exception as e:
        print(f"[capture] WARNING: could not compute contact displacement for meta.json: {e!r}", flush=True)
    return parts


# ──────────────────────────────────────────────────────────────────────────────
# MatteCapture
# ──────────────────────────────────────────────────────────────────────────────

class MatteCapture:
    """Owns the render-side state: matte ground, lights, per-env cameras, render products,
    annotators and the PNG writer pool. A no-op when `args.record` is False, so the play
    script can call into it unconditionally."""

    def __init__(self, env, args, obj_obb: dict, tag: str = "capture"):
        self.enabled = bool(getattr(args, "record", False))
        if not self.enabled:
            return

        import carb
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, Sdf, UsdGeom, Vt

        self._Gf, self._Sdf, self._UsdGeom, self._Vt = Gf, Sdf, UsdGeom, Vt
        self._rep = rep
        self._settings = carb.settings.get_settings()

        self.env = env
        self.args = args
        if args.robot_screen_deg is not None and len(args.robot_screen_deg) not in (1, 2):
            raise ValueError(f"--robot_screen_deg takes 1 value (DEG) or 2 (FROM TO), got {args.robot_screen_deg}")
        self.obj_obb = obj_obb
        self.stage = omni.usd.get_context().get_stage()

        self.env_ids = (list(range(env.num_envs)) if args.record_envs is None
                        else [int(i) for i in args.record_envs])
        if any(i < 0 or i >= env.num_envs for i in self.env_ids):
            raise ValueError(f"--record_envs {self.env_ids} out of range for num_envs={env.num_envs}")

        # Capture cadence. Fixed step count if asked for; otherwise a sim-time accumulator, so a
        # target fps that does not evenly divide the env step rate (24 fps against 60 Hz steps ->
        # 2.5 steps/frame) still plays back at the correct speed instead of being rounded to 30.
        self._frame_dt = 1.0 / args.video_fps
        self._sim_time = 0.0
        self._next_frame_t = 0.0
        if args.capture_every is not None:
            self.capture_every = max(1, int(args.capture_every))
            self.effective_fps = 1.0 / (env.step_dt * self.capture_every)
        else:
            self.capture_every = None
            self.effective_fps = args.video_fps
            steps_per_frame = 1.0 / (env.step_dt * args.video_fps)
            if abs(steps_per_frame - round(steps_per_frame)) > 1e-6:
                print(f"[capture] NOTE: {args.video_fps:g} fps is {steps_per_frame:.2f} env steps per "
                      f"frame, so frames alternate between {math.floor(steps_per_frame)} and "
                      f"{math.ceil(steps_per_frame)} steps apart. Average speed is exact; motion "
                      f"carries a little judder. --capture_every gives an even cadence at a different "
                      f"fps.", flush=True)

        # Output tree.
        if args.record_dir:
            self.out_dir = args.record_dir
        else:
            import time as _time
            obj = os.path.splitext(os.path.basename(getattr(args, "usd_path", None) or "object"))[0]
            self.out_dir = os.path.join(
                str(cfg["render_output_dir"]),
                f"{tag}_{obj}_{_time.strftime('%Y%m%d_%H%M%S')}",
            )
        self.sort_by_contact = bool(getattr(args, "sort_by_contact", False))
        if self.sort_by_contact:
            # Per-env episode bookkeeping. Frames of the running episode go to a staging dir and
            # are filed (or dropped) by end_episodes() once the episode's outcome is known.
            self._ep_idx = {i: 0 for i in self.env_ids}
            self._ep_frames = {i: 0 for i in self.env_ids}
            self._ep_futures = {i: [] for i in self.env_ids}
            self._clip_counts = {}
            # {env_id: displacement dict} of the contact that ended the running episode, set by
            # contact_parts_from_logger() and consumed by _file_episode().
            self._ep_displacement = {}
            # One thread, so filing jobs run in order and never race each other on makedirs.
            self._filer = ThreadPoolExecutor(max_workers=1)
            self._filing = []
        else:
            for i in self.env_ids:
                os.makedirs(os.path.join(self.out_dir, f"env{i}"), exist_ok=True)

        if args.settle_frames > 0:
            self.settle_frames = args.settle_frames
        elif args.cap_renderer == "pt":
            # A moving scene restarts path-tracing accumulation every frame, so each output frame
            # needs enough passes of its own to reach totalSpp -- there is nothing to carry over.
            self.settle_frames = math.ceil(args.spp / max(1, args.spp_per_frame)) + 6
        else:
            # DLAA/DLSS reuse history, and the one shared camera jumps between envs every frame,
            # so give the temporal filter a few passes to drop the previous env's image.
            self.settle_frames = 2 if args.cap_aa in ("off", "fxaa") else 8

        if args.cap_renderer == "rt" and args.cap_aa in ("fxaa", "taa"):
            print(f"[capture] WARNING: --cap_aa {args.cap_aa} overwrites alpha with 1 in Real-Time -- "
                  f"frames will be fully opaque. Use dlaa, dlss or off for transparency.", flush=True)

        self.frame_idx = 0
        self._step_idx = 0
        self._pool = ThreadPoolExecutor(max_workers=max(1, args.png_workers))
        self._pending = []

        # Cached object-frame offsets, resolved once (they never change).
        self._obb_centroid = np.asarray(obj_obb["centroid"], dtype=np.float64)   # object-local XY
        self._obb_angle = float(obj_obb["angle_offset"])
        obj_h = float(obj_obb.get("object_height", 1.0))
        self._look_z = args.cam_look_z if args.cam_look_z is not None else max(0.9, 0.6 * obj_h)

        self._make_ground_matte()
        self._make_env_panels()
        self._setup_lights()
        self._make_cameras()
        self.apply_render_settings()

        print(f"[capture] {len(self.env_ids)} env(s) -> {args.cap_width}x{args.cap_height} RGBA, "
              f"{self.effective_fps:g} fps, "
              f"renderer={args.cap_renderer}, {self.settle_frames} render pass(es)/frame", flush=True)
        print(f"[capture] output: {self.out_dir}", flush=True)

    # ── scene setup ───────────────────────────────────────────────────────────

    def _flag_matte(self, prim):
        """Matte object (invisible to the camera, still catches shadows into alpha). In 'pt' also
        invisible to secondary rays (contributes nothing to reflections / GI); not in 'rt', where
        that flag makes the matte surface render solid (opaque, no caught shadow)."""
        Sdf = self._Sdf
        prim.CreateAttribute("primvars:isMatteObject", Sdf.ValueTypeNames.Bool, custom=True).Set(True)
        if self.args.cap_renderer == "pt":
            prim.CreateAttribute("primvars:invisibleToSecondaryRays", Sdf.ValueTypeNames.Bool,
                                 custom=True).Set(True)

    def _make_ground_matte(self):
        """Replace the grid ground's VISUAL with a plain matte shadow-catcher quad.

        The matte flag does not survive a bound material: the stock ground asset's
        /World/ground/Environment/Geometry has the grid texture bound to it and keeps
        rendering as an ordinary opaque surface no matter what primvars are authored on it
        (the same thing that made a CuboidCfg+PreviewSurface fail as a matte in
        utils/thesis_visualization.py --mode obb_viz). What does work is a bare single-quad
        UsdGeom.Mesh with no material at all -- exactly what the GUI's "Set is matte object"
        is applied to.

        So: hide the visual mesh, leave /World/ground/GroundPlane/CollisionPlane completely
        untouched (the robot stands on the same collider it always did -- physics is
        identical), and author our own quad on top of it as the matte surface.
        """
        UsdGeom, Gf, Vt = self._UsdGeom, self._Gf, self._Vt

        ground = self.stage.GetPrimAtPath("/World/ground")
        if ground and ground.IsValid():
            hidden = []
            # Searched for rather than hard-coded: a plain GroundPlaneCfg puts them directly
            # under /World/ground, a TerrainImporterCfg(terrain_type="plane") -- the Anymal
            # navigation cfg -- one level down at /World/ground/terrain/.
            from pxr import Usd
            for prim in Usd.PrimRange(ground):
                if prim.GetName() in ("Environment", "GroundPlane"):
                    UsdGeom.Imageable(prim).MakeInvisible()
                    hidden.append(str(prim.GetPath()))
            print(f"[capture] ground visuals hidden: {hidden} (colliders untouched)", flush=True)
        else:
            print("[capture] WARNING: no /World/ground prim found.", flush=True)

        half = self.args.floor_size / 2.0
        # A hair above the collider so it is the surface the camera rays hit, not the hidden grid
        # mesh underneath it (which would z-fight for the shadow).
        floor = self._quad(
            "/World/MatteFloor",
            [(-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0)],
            translate=(0.0, 0.0, float(self.args.floor_z)),
        )
        self._flag_matte(floor)
        print(f"[capture] matte floor: /World/MatteFloor {self.args.floor_size:.0f}x"
              f"{self.args.floor_size:.0f} m at z={self.args.floor_z} "
              f"(isMatteObject{' + invisibleToSecondaryRays' if self.args.cap_renderer == 'pt' else ''}), "
              f"half-extent {half:.0f} m", flush=True)

    def _quad(self, path, pts, scale=None, translate=None):
        """A bare single-quad Mesh, authored the way contact_pts_meramec.usd authors its matte
        Plane: explicit normals and subdivisionScheme='none' (without the latter USD is free to
        apply catmullClark, which pulls a lone quad in towards its centre)."""
        UsdGeom, Gf, Vt = self._UsdGeom, self._Gf, self._Vt
        mesh = UsdGeom.Mesh.Define(self.stage, path)
        mesh.CreatePointsAttr(Vt.Vec3fArray([tuple(v) for v in pts]))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
        lo = [min(v[k] for v in pts) for k in range(3)]
        hi = [max(v[k] for v in pts) for k in range(3)]
        mesh.CreateExtentAttr(Vt.Vec3fArray([tuple(lo), tuple(hi)]))
        mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        a = np.asarray(pts[1], dtype=float) - np.asarray(pts[0], dtype=float)
        b = np.asarray(pts[2], dtype=float) - np.asarray(pts[0], dtype=float)
        nrm = np.cross(a, b)
        nrm = nrm / (np.linalg.norm(nrm) or 1.0)
        mesh.CreateNormalsAttr(Vt.Vec3fArray([tuple(float(c) for c in nrm)] * 4))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        api = UsdGeom.XformCommonAPI(mesh.GetPrim())
        if scale is not None:
            api.SetScale(Gf.Vec3f(*scale))
        if translate is not None:
            api.SetTranslate(Gf.Vec3d(*translate))
        return mesh.GetPrim()

    def _make_env_panels(self):
        """Four vertical matte panels boxing in each filmed env.

        Envs are cloned into one shared stage, so with a wide lens a neighbouring env's robot and
        chair can sit well inside the frustum (at 60 deg hFOV the view is ~35 m across at 30 m
        out). Raising --env_spacing alone only pushes them further away, it never removes them.
        A matte panel is the compositing answer: invisible itself, but it holds out everything
        behind it, so neighbours simply are not in the plate.

        The panels carry `doNotCastShadows` -- that primvar is the one contact_pts_meramec.usd
        puts on its contact spheres -- because an 8 m matte wall is still a shadow caster, and
        without it each env would sit in the shadow of its own enclosure.
        """
        self._panels = {}
        if not self.args.env_panels:
            return
        a = self.args
        half = a.panel_dist if a.panel_dist is not None else a.cam_dist + 3.0
        min_half = a.cam_dist + 1.5
        if half < min_half:
            print(f"[capture] WARNING: --panel_dist {half:.1f} m can put the camera ({a.cam_dist:.1f} m "
                  f"from an object that sits up to ~1.5 m off the env origin) OUTSIDE its own panel "
                  f"box, which holds out the entire shot. Raising it to {min_half:.1f} m.", flush=True)
            half = min_half
        spacing = float(getattr(self.env.cfg.scene, "env_spacing", 30.0))
        if half > spacing - 2.0:
            print(f"[capture] WARNING: panel box +/-{half:.1f} m reaches into the neighbouring envs "
                  f"(env_spacing {spacing:.1f} m), so a neighbour's robot/object can end up INSIDE this "
                  f"env's box and stay visible. Raise --env_spacing above {half + 2.0:.1f} m.", flush=True)
        h = a.panel_height
        cam_z = self._look_z + a.cam_dist * math.sin(math.radians(a.cam_el_deg))
        if cam_z >= h:
            print(f"[capture] WARNING: camera height {cam_z:.2f} m is at/above the {h:.2f} m panel top, "
                  f"so neighbouring envs can show over the walls. Raise --panel_height or lower "
                  f"--cam_el_deg / --cam_look_z.", flush=True)
        origins = self.env.scene.env_origins.detach().cpu().numpy()

        n = 0
        for i in self.env_ids:
            self._panels[i] = []
            ox, oy, oz = (float(origins[i, 0]), float(origins[i, 1]), float(origins[i, 2]))
            # +X, -X, +Y, -Y walls of a box of half-width `half`, standing on the env's ground.
            walls = {
                "px": [(half, -half, 0), (half, half, 0), (half, half, h), (half, -half, h)],
                "nx": [(-half, half, 0), (-half, -half, 0), (-half, -half, h), (-half, half, h)],
                "py": [(half, half, 0), (-half, half, 0), (-half, half, h), (half, half, h)],
                "ny": [(-half, -half, 0), (half, -half, 0), (half, -half, h), (-half, -half, h)],
            }
            for name, pts in walls.items():
                prim = self._quad(f"/World/MattePanels/env{i}_{name}", pts,
                                  translate=(ox, oy, oz))
                self._flag_matte(prim)
                prim.CreateAttribute("primvars:doNotCastShadows", self._Sdf.ValueTypeNames.Bool,
                                     custom=True).Set(True)
                self._panels[i].append(prim)
                n += 1
        print(f"[capture] matte occluder panels: {n} panel(s), +/-{half:.1f} m around each env, "
              f"{h:.1f} m tall; only the filmed env's box is live during its shot", flush=True)

    def _show_panels_for(self, i):
        """Only env i's box is visible while env i is being rendered.

        Every env's panels live in the one shared stage, and a matte wall holds out whatever is
        behind it in EVERY shot, not just its own env's. Leaving all boxes live would let one env's
        wall erase another env's robot and object whenever a camera looks through it. Since the
        envs are rendered one at a time anyway, toggling visibility per shot makes each box apply
        to its own env only."""
        if not self._panels:
            return
        UsdGeom = self._UsdGeom
        for j, prims in self._panels.items():
            for prim in prims:
                img = UsdGeom.Imageable(prim)
                if j == i:
                    img.MakeVisible()
                else:
                    img.MakeInvisible()

    def _setup_lights(self):
        """Every light out of the primary ray (so empty space stays alpha=0) plus an optional
        directional key so the matte floor has a shadow to catch."""
        import isaaclab.sim as sim_utils
        Gf, Sdf = self._Gf, self._Sdf
        a = self.args

        # Every dome light in the scene, not just /World/DomeLight: the locomotion-derived cfgs
        # (Anymal) spawn theirs at /World/skyLight with an HDR sky texture. The texture is
        # dropped too, so the fill is the same neutral white for every robot instead of tinting
        # the caught shadow blue.
        from pxr import UsdLux
        light_paths = []
        for prim in self.stage.Traverse():
            if prim.IsA(UsdLux.DomeLight):
                dome = UsdLux.DomeLight(prim)
                dome.CreateIntensityAttr().Set(a.dome_intensity)
                tex = dome.GetTextureFileAttr()
                if tex and tex.HasAuthoredValue():
                    tex.Clear()
                light_paths.append(str(prim.GetPath()))
        if not light_paths:
            print("[capture] no dome light in the scene; only the key light will illuminate it.", flush=True)

        if a.key_intensity > 0.0:
            key_path = "/World/CaptureKeyLight"
            cfg = sim_utils.DistantLightCfg(intensity=a.key_intensity, color=(1.0, 0.98, 0.95),
                                            angle=a.key_angle_deg)
            cfg.func(key_path, cfg)
            # A DistantLight shines down its own -Z, so orient it to point along `d`
            # (from the light toward the scene) instead of straight down, or the shadow lands
            # directly under the robot and reads as no shadow at all.
            el, az = math.radians(a.key_el_deg), math.radians(a.key_az_deg)
            d = Gf.Vec3d(-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el))
            d = d.GetNormalized()
            z = -d
            up = Gf.Vec3d(0, 0, 1)
            if abs(Gf.Dot(z, up)) > 0.999:
                up = Gf.Vec3d(0, 1, 0)
            x = Gf.Cross(up, z).GetNormalized()
            y = Gf.Cross(z, x).GetNormalized()
            R = Gf.Matrix3d(x[0], x[1], x[2], y[0], y[1], y[2], z[0], z[1], z[2])
            xf = self._UsdGeom.Xformable(self.stage.GetPrimAtPath(key_path))
            xf.ClearXformOpOrder()
            xf.AddOrientOp(self._UsdGeom.XformOp.PrecisionDouble).Set(R.ExtractRotation().GetQuat())
            light_paths.append(key_path)

        # Take every light out of the primary ray. This is what actually makes the background
        # transparent: backgroundZeroAlpha only zeroes the alpha of rays that hit NOTHING, and a
        # dome light is something -- left visible it paints a flat opaque grey over the whole
        # frame. Authored through IsaacLab's own setter (same call DomeLightCfg's
        # visible_in_primary_ray goes through) rather than a raw CreateAttribute, so the
        # attribute lands with the type/namespace the RTX renderer actually reads.
        from isaaclab.sim.utils import safe_set_attribute_on_usd_prim
        for lp in light_paths:
            prim = self.stage.GetPrimAtPath(lp)
            if not (prim and prim.IsValid()):
                print(f"[capture] WARNING: light {lp} not found -- it may render into the background.", flush=True)
                continue
            safe_set_attribute_on_usd_prim(prim, "visibleInPrimaryRay", False, camel_case=False)
            got = prim.GetAttribute("visibleInPrimaryRay")
            print(f"[capture] {lp}: visibleInPrimaryRay="
                  f"{got.Get() if got and got.IsValid() else 'NOT SET'}", flush=True)

    def _make_cameras(self):
        """ONE camera and ONE render product, re-aimed at each env in turn.

        Not one render product per env: four path-traced render products launch four times per
        frame, which exhausts the RTX descriptor pool ("Unable to allocate descriptor sets" /
        "Failed to allocate ParameterBlock resources", after which get_data() hands back empty
        buffers) and fills 24 GB of VRAM at 720p. Visiting the envs sequentially costs the same
        total samples -- path-tracing cost is per pixel-sample either way -- with a quarter of
        the live render state.
        """
        UsdGeom, Gf = self._UsdGeom, self._Gf
        a = self.args
        self.cam_path = "/World/CaptureCam"
        cam = UsdGeom.Camera.Define(self.stage, self.cam_path)
        cam.GetHorizontalApertureAttr().Set(20.955)   # 35mm-equivalent sensor width
        cam.GetFocalLengthAttr().Set(a.cam_focal)
        cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 1000.0))
        self.render_product = self._rep.create.render_product(
            self.cam_path, resolution=(a.cap_width, a.cap_height))
        self.annot = self._rep.AnnotatorRegistry.get_annotator("LdrColor")   # RGBA
        self.annot.attach([self.render_product])
        # env index -> (eye, target), filled in by place_cameras().
        self._cam_pose = {}

    def _aim_camera(self, i):
        UsdGeom, Gf = self._UsdGeom, self._Gf
        eye, target = self._cam_pose[i]
        xf = UsdGeom.Xformable(self.stage.GetPrimAtPath(self.cam_path))
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(eye)
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(_look_at_quat(eye, target, Gf))

    def apply_render_settings(self):
        """Carb settings for transparent alpha + matte shadow catcher. Re-applied after
        sim.reset(), since renderer init resets some of them."""
        if not self.enabled:
            return
        s, a = self._settings, self.args

        if a.cap_renderer == "pt":
            self._rep.settings.set_render_pathtraced(samples_per_pixel=a.spp)
            s.set("/rtx/pathtracing/optixDenoiser/enabled", True)
            s.set("/rtx/pathtracing/optixDenoiser/blendFactor", 0.0)
            s.set("/rtx/pathtracing/optixDenoiser/AOV", True)
            s.set("/rtx/pathtracing/spp", a.spp_per_frame)
            s.set("/rtx/pathtracing/clampSpp", max(1, a.spp_per_frame))
            s.set("/rtx/pathtracing/fireflyFilter/enabled", True)
            s.set("/rtx/pathtracing/fireflyFilter/maxIntensityPerSample", a.firefly_clamp)
            s.set("/rtx/pathtracing/fireflyFilter/maxIntensityPerSampleDiffuse", a.firefly_clamp)
            s.set("/rtx/pathtracing/fireflyFilter/maxPerEmissiveIntensity", a.firefly_clamp)
            # Mid value: too high OOMs VRAM, too low exhausts the descriptor pool.
            s.set("/rtx/pathtracing/maxSamplesPerLaunch", a.max_samples_per_launch)
        else:
            # Pass the AA explicitly: the replicator default is FXAA, which kills alpha.
            self._rep.settings.set_render_rtx_realtime(antialiasing=a.cap_aa.upper())

        # ── transparency / matte shadow catcher (exact GUI setting paths) ──
        # THE one that decides whether any alpha survives at all: Kit's frame-capture path
        # stamps alpha to 1 unless this is off (omni.kit.capture.viewport sets it to
        # `not save_alpha`). With it left at its default every pixel comes back 255 no matter
        # how the backgroundZeroAlpha settings below are configured.
        s.set("/app/captureFrame/setAlphaTo1", False)
        # Keep RGB straight (un-premultiplied); premultiplying is for HDR/EXR output.
        s.set("/rtx/post/backgroundZeroAlpha/premultiplyColorByAlpha", False)
        s.set("/rtx/post/backgroundZeroAlpha/enabled", True)             # "save alpha channel"
        s.set("/rtx/matteObject/enabled", True)
        s.set("/rtx/post/matteObject/enableShadowCatcher", True)
        # outputAlphaInComposite is ignored unless Composite-in-Editor is OFF.
        s.set("/rtx/post/backgroundZeroAlpha/backgroundComposite", False)
        s.set("/rtx/post/backgroundZeroAlpha/outputAlphaInComposite", True)
        s.set("/rtx/post/motionblur/enabled", False)
        s.set("/rtx/ecoMode/enabled", False)

    # ── spawn filtering ───────────────────────────────────────────────────────

    def _robot_cam_angle(self, obj_poses, robot_xy):
        """(N,) signed top-down angle (rad, CCW) at the object's OBB centroid from the camera's
        direction to the robot's direction. 0 = robot between object and camera."""
        import torch
        yaw = 2.0 * torch.atan2(obj_poses[:, 6], obj_poses[:, 3])
        c, s = torch.cos(yaw), torch.sin(yaw)
        ox, oy = float(self._obb_centroid[0]), float(self._obb_centroid[1])
        cx = obj_poses[:, 0] + c * ox - s * oy
        cy = obj_poses[:, 1] + s * ox + c * oy
        az = yaw + math.radians(self.args.cam_az_deg)
        ang = torch.atan2(robot_xy[:, 1] - cy, robot_xy[:, 0] - cx) - az
        return torch.atan2(torch.sin(ang), torch.cos(ang))

    def robot_off_screen_bearing(self, obj_poses, robot_xy):
        """(N,) bool: True where the robot does NOT sit at --robot_screen_deg (+/- tol) from the
        object as seen through the camera. Seen from a camera in direction u, the viewer faces -u
        and their left is -u rotated +90 deg, i.e. u rotated -90: screen angle = -CCW angle."""
        import torch
        screen = -self._robot_cam_angle(obj_poses, robot_xy)
        degs = self.args.robot_screen_deg
        if len(degs) == 1:
            d = screen - math.radians(degs[0])
            d = torch.atan2(torch.sin(d), torch.cos(d))
            return d.abs() > math.radians(self.args.robot_screen_tol_deg)
        # FROM..TO sweeping in increasing screen angle, wrapping past 360.
        lo = math.radians(degs[0])
        width = math.radians((degs[1] - degs[0]) % 360.0)
        return torch.remainder(screen - lo, 2 * math.pi) > width

    def robot_behind_object(self, obj_poses, robot_xy):
        """(N,) bool: True where the camera would see the robot behind the object.

        obj_poses: (N, 7) [x, y, z, qw, qx, qy, qz] object root poses (yaw-only) and robot_xy:
        (N, 2) robot root positions, both in the same frame (env-local, as reset_to() takes
        them). The camera sits at azimuth yaw + --cam_az_deg around the object's OBB centroid
        (see place_cameras()), so the test is the top-down angle, at that centroid, between
        the camera and the robot."""
        import torch
        yaw = 2.0 * torch.atan2(obj_poses[:, 6], obj_poses[:, 3])
        c, s = torch.cos(yaw), torch.sin(yaw)
        ox, oy = float(self._obb_centroid[0]), float(self._obb_centroid[1])
        cx = obj_poses[:, 0] + c * ox - s * oy
        cy = obj_poses[:, 1] + s * ox + c * oy
        az = yaw + math.radians(self.args.cam_az_deg)
        dx, dy = robot_xy[:, 0] - cx, robot_xy[:, 1] - cy
        cos_ang = (dx * torch.cos(az) + dy * torch.sin(az)) / torch.sqrt(dx * dx + dy * dy).clamp(min=1e-6)
        return cos_ang < math.cos(math.radians(self.args.cam_robot_max_deg))

    def sample_visible_spawns(self, sample_fn, num, robot_xy, max_rounds: int = 100):
        """Draw `num` object spawn poses with `sample_fn`, redrawing the ones that would put the
        robot behind the object from the camera (see robot_behind_object()).

        sample_fn(idx) -> (len(idx), 7) poses for the batch entries `idx` (a LongTensor), so
        per-entry spawn arguments (e.g. H1's per-env robot_front_x) can be indexed along.
        With --robot_screen_deg, redraws until the robot sits at that on-screen direction instead.
        Without --record, or with --cam_robot_max_deg >= 180 (and no --robot_screen_deg), this is
        a single plain draw."""
        import torch
        device = robot_xy.device
        poses = sample_fn(torch.arange(num, device=device)).to(device)
        if not self.enabled:  # self.args only exists with --record
            return poses
        screen = self.args.robot_screen_deg is not None
        if not screen and self.args.cam_robot_max_deg >= 180.0:
            return poses
        test = self.robot_off_screen_bearing if screen else self.robot_behind_object
        if screen:
            max_rounds = max(max_rounds, 500)  # a narrow on-screen window accepts only a sliver of draws
        for _ in range(max_rounds):
            bad = test(poses, robot_xy).nonzero(as_tuple=True)[0]
            if bad.numel() == 0:
                return poses
            poses[bad] = sample_fn(bad).to(device)
        print(f"[capture] WARNING: {bad.numel()} spawn(s) still failed the robot-placement filter after "
              f"{max_rounds} redraws; using them anyway (raise --cam_robot_max_deg / "
              f"--robot_screen_tol_deg).", flush=True)
        return poses

    # ── per-frame work ────────────────────────────────────────────────────────

    def place_cameras(self, env_ids=None):
        """Park each filmed env's camera at the configured offset in THAT env's object frame.

        Position and yaw both come from the object, so the object presents the same face at the
        same distance in every env -- the robot is the only thing that differs between clips.
        Call this right after a respawn (and only then, unless --cam_track)."""
        if not self.enabled:
            return
        UsdGeom, Gf = self._UsdGeom, self._Gf
        a = self.args

        obj = self.env.scene["aff_object"]
        pos = obj.data.root_pos_w.detach().cpu().numpy()
        quat = obj.data.root_quat_w.detach().cpu().numpy()
        yaw = _yaw_from_quat(quat)
        origins = self.env.scene.env_origins.detach().cpu().numpy()

        if env_ids is None:
            todo = self.env_ids
        else:
            ids = env_ids.detach().cpu().numpy().tolist() if hasattr(env_ids, "detach") else list(env_ids)
            todo = [i for i in ids if i in self.env_ids]

        el = math.radians(a.cam_el_deg)
        for i in todo:
            c, s = math.cos(yaw[i]), math.sin(yaw[i])
            # OBB centroid in world: the object's root is not its visual centre, and aiming at
            # the root instead would shift the framing per object.
            cx = pos[i, 0] + c * self._obb_centroid[0] - s * self._obb_centroid[1]
            cy = pos[i, 1] + s * self._obb_centroid[0] + c * self._obb_centroid[1]
            ground_z = float(origins[i, 2])

            az = yaw[i] + math.radians(a.cam_az_deg)
            eye = Gf.Vec3d(
                float(cx + a.cam_dist * math.cos(el) * math.cos(az)),
                float(cy + a.cam_dist * math.cos(el) * math.sin(az)),
                float(ground_z + self._look_z + a.cam_dist * math.sin(el)),
            )
            target = Gf.Vec3d(float(cx), float(cy), float(ground_z + self._look_z))
            self._cam_pose[i] = (eye, target)

    def maybe_capture(self) -> bool:
        """Call once per env.step(). Renders + writes a frame on the capture cadence.
        Returns True once --max_frames has been reached (the play script's loop should stop)."""
        if not self.enabled:
            return False
        self._step_idx += 1
        if self.capture_every is not None:
            if self._step_idx % self.capture_every:
                return False
        else:
            self._sim_time += self.env.step_dt
            if self._sim_time + 1e-9 < self._next_frame_t:
                return False
            self._next_frame_t += self._frame_dt

        if self.args.cam_track:
            self.place_cameras()

        # The play scripts step physics with render=False, and IsaacLab only auto-renders for a
        # GUI or its own sensor classes -- this is a raw replicator render product, so drive the
        # renderer explicitly, and only on frames we actually keep. Physics is frozen for the
        # whole sweep, so all four envs' frames are the same instant.
        arr = None
        for i in self.env_ids:
            self._aim_camera(i)
            self._show_panels_for(i)
            for _ in range(self.settle_frames):
                self.env.sim.render()
            arr = np.asarray(self.annot.get_data())
            if arr.size == 0:
                print(f"[capture] WARNING: empty buffer for env{i} frame {self.frame_idx} -- if this "
                      f"repeats, lower --cap_width/--cap_height or --max_samples_per_launch "
                      f"(descriptor-pool exhaustion returns empty buffers).", flush=True)
                continue
            if arr.ndim == 1:
                arr = arr.reshape(self.args.cap_height, self.args.cap_width, -1)
            if self.sort_by_contact:
                ep_dir = self._staging_dir(i)
                if self._ep_frames[i] == 0:
                    os.makedirs(ep_dir, exist_ok=True)
                path = os.path.join(ep_dir, f"frame_{self._ep_frames[i]:06d}.png")
                self._ep_frames[i] += 1
            else:
                path = os.path.join(self.out_dir, f"env{i}", f"frame_{self.frame_idx:06d}.png")
            fut = self._pool.submit(_write_png, arr.astype(np.uint8).copy(), path, self.args.alpha_floor)
            self._pending.append(fut)
            if self.sort_by_contact:
                self._ep_futures[i].append(fut)

        # Keep the queue bounded, or a slow disk turns into unbounded RAM growth.
        if len(self._pending) > 4 * len(self.env_ids):
            self._pending = [f for f in self._pending if not f.done()]
            while len(self._pending) > 8 * len(self.env_ids):
                self._pending.pop(0).result()

        if self.frame_idx == 0 and arr is not None and arr.size:
            self._report_alpha(arr)
            self._t0 = _time.time()
        self.frame_idx += 1
        if self.frame_idx % 25 == 0:
            el = _time.time() - self._t0
            print(f"[capture] {self.frame_idx} frames, {el / self.frame_idx:.2f} s/frame "
                  f"({self.frame_idx / self.effective_fps:.1f} s of footage)", flush=True)
        return self.args.max_frames > 0 and self.frame_idx >= self.args.max_frames

    # ── per-episode clips (--sort_by_contact) ────────────────────────────────

    def _staging_dir(self, i):
        return os.path.join(self.out_dir, "_staging", f"env{i}_ep{self._ep_idx[i]:05d}")

    def end_episodes(self, env_ids, contact_parts=None, reasons=None):
        """Close the running episode of each env in `env_ids` and file its clip.

        Call from the play script's reset branch, BEFORE the respawned envs' next maybe_capture()
        (frames captured after this go to the new episode).

        contact_parts: {env_id: [body part, ...]} for envs whose episode ended on a logged
            contact, primary part first. Envs not in it ended without one.
        reasons: optional {env_id: str} for the non-contact ends (e.g. "timeout", "stall"),
            used as the no_contact/ subfolder with --keep_no_contact.
        """
        if not (self.enabled and self.sort_by_contact):
            return
        contact_parts = contact_parts or {}
        reasons = reasons or {}
        ids = env_ids.detach().cpu().numpy().tolist() if hasattr(env_ids, "detach") else list(env_ids)
        for i in ids:
            if i not in self._ep_idx:
                continue
            parts = contact_parts.get(i)
            if parts:
                dest_parent = os.path.join(self.out_dir, "contacts", _safe_name(parts[0]))
                label = parts[0]
            elif self.args.keep_no_contact:
                label = f"no_contact/{reasons.get(i, 'unknown')}"
                dest_parent = os.path.join(self.out_dir, "no_contact", _safe_name(reasons.get(i, "unknown")))
            else:
                dest_parent, label = None, None
            self._file_episode(i, dest_parent, label, parts, reasons.get(i, "contact" if parts else None))

    def _file_episode(self, i, dest_parent, label, parts, reason):
        n = self._ep_frames[i]
        src = self._staging_dir(i)
        futures = self._ep_futures[i]
        name = f"env{i}_ep{self._ep_idx[i]:05d}"
        # Popped unconditionally so a contact's displacement can never leak into a later episode.
        displacement = self._ep_displacement.pop(i, None)
        if not parts:
            displacement = None
        if n > 0:
            if dest_parent is not None:
                self._clip_counts[label] = self._clip_counts.get(label, 0) + 1
            meta = {
                "env": i, "episode": self._ep_idx[i], "frames": n, "fps": self.effective_fps,
                "end_reason": reason, "primary_part": parts[0] if parts else None,
                "touching_parts": list(parts) if parts else [],
                # Logged contact's displacement (ContactLogger.logged_displacements(): dpos_obj =
                # contact_pos_obj_t1 - contact_pos_obj_t0 in the t0 object frame, metres, same
                # as the parsed pkl). None for episodes that did not end on a logged contact.
                "displacement": displacement,
            }
            self._filing.append(self._filer.submit(_file_clip, futures, src, dest_parent, name, meta))
        self._ep_idx[i] += 1
        self._ep_frames[i] = 0
        self._ep_futures[i] = []

    _DEBUG_SETTINGS = (
        "/app/captureFrame/setAlphaTo1",
        "/rtx/post/backgroundZeroAlpha/enabled",
        "/rtx/post/backgroundZeroAlpha/backgroundComposite",
        "/rtx/post/backgroundZeroAlpha/outputAlphaInComposite",
        "/rtx/post/backgroundZeroAlpha/premultiplyColorByAlpha",
        "/rtx/matteObject/enabled",
        "/rtx/post/matteObject/enableShadowCatcher",
        "/rtx/rendermode",
    )

    def _dump_settings(self):
        vals = {k: self._settings.get(k) for k in self._DEBUG_SETTINGS}
        print(f"[capture][diag] live render settings: {vals}", flush=True)

    def _report_alpha(self, arr):
        self._dump_settings()
        if arr.ndim == 3 and arr.shape[2] == 4:
            al = arr[..., 3]
            print(f"[capture][diag] first frame {arr.shape} alpha min={al.min()} max={al.max()} "
                  f"frac<8={(al < 8).mean():.3f} | corner RGBA={arr[0, 0].tolist()}", flush=True)
            if (al < 8).mean() < 0.01:
                print("[capture][diag] WARNING: almost nothing is transparent -- check that the dome "
                      "light really is out of the primary ray and that no skybox is enabled.", flush=True)
        else:
            print(f"[capture][diag] WARNING: no alpha channel in the buffer (shape {arr.shape}); "
                  "backgroundZeroAlpha may be unsupported in this build.", flush=True)

    def close(self):
        if not self.enabled:
            return
        if self.sort_by_contact:
            # Episodes still running when the run stops never reached an outcome.
            for i in self.env_ids:
                parent = os.path.join(self.out_dir, "no_contact", "unfinished") if self.args.keep_no_contact else None
                self._file_episode(i, parent, "no_contact/unfinished" if parent else None, None, "unfinished")
        for f in self._pending:
            f.result()
        self._pool.shutdown(wait=True)
        if self.sort_by_contact:
            for f in self._filing:
                f.result()
            self._filer.shutdown(wait=True)
            shutil.rmtree(os.path.join(self.out_dir, "_staging"), ignore_errors=True)
            print(f"[capture] clips per body part -> {self.out_dir}:", flush=True)
            for label, cnt in sorted(self._clip_counts.items()):
                print(f"[capture]   {label}: {cnt}", flush=True)
            print(f"[capture] encode a clip: ffmpeg -framerate {self.effective_fps:g} -i "
                  f"<clip_dir>/frame_%06d.png -c:v libx264 -pix_fmt yuv420p -crf 18 <clip_dir>.mp4",
                  flush=True)
        try:
            self.render_product.destroy()
        except Exception:
            pass
        print(f"[capture] wrote {self.frame_idx} frame(s) per env -> {self.out_dir}", flush=True)
        if self.frame_idx and not self.sort_by_contact:
            print(encode_hint(self.out_dir, self.env_ids, self.effective_fps), flush=True)


def encode_hint(out_dir, env_ids, fps) -> str:
    """ffmpeg recipes that keep the alpha channel.

    MP4 / H.264 cannot store alpha at all: encoding these frames to .mp4 silently flattens
    them (and libx264 picks the High 4:4:4 profile from RGBA input, which many players and
    editors refuse to open). Alpha survives only in a codec that carries it."""
    lines = ["[capture] encode WITH alpha (MP4/H.264 cannot hold alpha -- do not use it here):"]
    for i in env_ids:
        src = os.path.join(out_dir, f"env{i}", "frame_%06d.png")
        base = os.path.join(out_dir, f"env{i}")
        lines += [
            f"  # env{i}: editors (Premiere / Resolve / Final Cut / After Effects) -> ProRes 4444",
            f"  ffmpeg -framerate {fps:g} -i {src} -c:v prores_ks -profile:v 4444 -vendor apl0 "
            f"-pix_fmt yuva444p10le {base}.mov",
            f"  # env{i}: web / slides -> VP9 WebM",
            f"  ffmpeg -framerate {fps:g} -i {src} -c:v libvpx-vp9 -pix_fmt yuva420p -auto-alt-ref 0 "
            f"-b:v 0 -crf 20 {base}.webm",
        ]
    return "\n".join(lines)


def _safe_name(s: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(s)) or "unknown"


def _file_clip(futures, src, dest_parent, name, meta):
    """Filer-thread job: wait until every PNG of the episode is on disk, then move the staged
    clip into place (dest_parent=None deletes it)."""
    for f in futures:
        f.result()
    if dest_parent is None:
        shutil.rmtree(src, ignore_errors=True)
        return
    os.makedirs(dest_parent, exist_ok=True)
    dest = os.path.join(dest_parent, name)
    shutil.move(src, dest)
    with open(os.path.join(dest, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)


def clean_rgba(arr: np.ndarray, alpha_floor: int = 4) -> np.ndarray:
    """Make an RGBA frame safe for video encoders and editors.

    1. Remove the denoiser's alpha noise floor with a smooth remap (see --alpha_floor).
    2. Zero the RGB wherever alpha ends up 0. The renderer leaves arbitrary colour under
       fully transparent pixels -- a grey smear with dark blobs and the matte floor's
       horizon line. It is invisible while alpha is honoured, but anything that drops or
       ignores alpha (H.264/MP4, most players, an editor that has not been told the clip has
       alpha) shows exactly that smear. Zeroed, the fallback is a clean black background.
       Pixels with alpha > 0 keep their colour, so the frame stays straight (unpremultiplied)
       alpha as PNG requires, and antialiased edges do not pick up a dark fringe.
    """
    out = arr.astype(np.float32)
    if out.shape[-1] != 4:
        return arr
    a = out[..., 3]
    if alpha_floor > 0:
        a = np.clip((a - alpha_floor) * (255.0 / (255.0 - alpha_floor)), 0.0, 255.0)
    out[..., 3] = a
    out[..., :3] *= (a > 0.5)[..., None]
    return np.rint(out).astype(np.uint8)


def _write_png(arr: np.ndarray, path: str, alpha_floor: int = 4):
    from PIL import Image
    if arr.shape[-1] == 4:
        Image.fromarray(clean_rgba(arr, alpha_floor), mode="RGBA").save(path, format="PNG")
    else:
        Image.fromarray(arr[..., :3], mode="RGB").save(path, format="PNG")



if __name__ == "__main__":
    # Clean an already-rendered capture in place (frames written before clean_rgba existed):
    #   python matte_capture.py presentation_render/<run> [--alpha_floor 4]
    import argparse
    import glob
    from PIL import Image

    ap = argparse.ArgumentParser(description="Clean RGBA capture frames in place for video encoding.")
    ap.add_argument("run_dir")
    ap.add_argument("--alpha_floor", type=int, default=4)
    ap.add_argument("--fps", type=float, default=24.0)
    cli = ap.parse_args()

    env_dirs = sorted(d for d in glob.glob(os.path.join(cli.run_dir, "env*")) if os.path.isdir(d))
    for d in env_dirs:
        frames = sorted(glob.glob(os.path.join(d, "frame_*.png")))
        for f in frames:
            Image.fromarray(clean_rgba(np.asarray(Image.open(f).convert("RGBA")), cli.alpha_floor),
                            mode="RGBA").save(f, format="PNG")
        print(f"cleaned {len(frames)} frame(s) in {d}")
    ids = [int(os.path.basename(d)[3:]) for d in env_dirs]
    print(encode_hint(cli.run_dir, ids, cli.fps))
