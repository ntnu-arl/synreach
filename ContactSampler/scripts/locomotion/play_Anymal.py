# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
Play Anymal with OBB-based spawning, driving the robot with its pre-trained BLIND
LOCOMOTION policy (the task's own PreTrainedPolicyAction, i.e. a (vx, vy, wz) base
velocity command) instead of random per-joint velocity targets or a goal-directed
navigation checkpoint. The robot spawns a short walk away from the object at a
RANDOM heading (--spawn_yaw_jitter) and simply walks into/past it until it makes
contact (or the episode times out), then respawns with a fresh random velocity
command.

The heading is random but the walk is not: the per-episode velocity command is the
object's bearing expressed in the robot's OWN frame, so the robot still travels
toward the object -- it just approaches sideways / backwards / diagonally instead
of always nose-first. That is what keeps contacts off the front legs (an always-
facing spawn made ~85% of ANYmal contacts front-leg touches).

This is the "locomotion" gather mode: every contact logged here is stamped
gather_mode="locomotion" (see ContactLogger below), which is what
pipeline/contact_loop.py's --locomotion pool counts/limits against in metadata.csv --
kept separate from the "random_joint_vel" and "policy" pools.

Spawning: identical to scripts/random_joint_vel/play_Anymal.py -- the robot's own
OBB is the MINIMUM clearance and its empirical kinematic FOOT-reach envelope (see
compute_reach_envelope()) the MAXIMUM -- except that the outer bound is pushed out
by --extra_spawn_distance (default 1 m) in every direction, so the robot has room
to actually take a few steps before reaching the object rather than starting within
one leg's reach of it.

Usage:
    python ContactSampler/scripts/locomotion/play_Anymal.py \
        --num_envs=64 --headless \
        --usd_path=/path/to/object.usd \
        --contacts_to_generate=5000

No gym task id / Hydra config resolution involved: the Anymal-C contact-sampler
"Play" env config is imported and instantiated directly.
"""

"""Launch Isaac Sim Simulator first."""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(_p for _p in _pl.Path(__file__).resolve().parents if (_p / "project_config.json").exists())))
from synreach_config import cfg
from tqdm import tqdm
import argparse
import sys
import os
import math
import numpy as np
from scipy.spatial import ConvexHull
import random

from isaaclab.app import AppLauncher

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
# scripts/ itself, so `import matte_capture` resolves to the side-car next door rather than to
# IsaacLab's own top-level `scripts` package, which is also on sys.path.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import matte_capture
import object_lookup

# Default subject for --record runs (the presentation/video object), used when no --usd_path
# is given. Data-gathering runs are unaffected: without --record the env cfg's own default
# object is still used.
RECORD_DEFAULT_USD = str(cfg["objects_root"] / "Assets/ArchVis/Commercial/Seating/Rave.usd")

parser = argparse.ArgumentParser(description="Play Anymal with OBB-based spawning and a pre-trained locomotion policy.")
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=0)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--usd_path", type=str, default=None)
object_lookup.add_args(parser)
parser.add_argument("--real-time", action="store_true", default=False)
parser.add_argument("--contacts_to_generate", type=int, default=1000)
parser.add_argument("--spawn_gap", type=float, default=None,
                    help="Max additional random clearance (m) between the robot's and the object's OBBs at spawn, "
                         "on top of them just touching. Defaults to (and is always clamped to) the robot's own "
                         "empirical kinematic reach envelope -- see compute_reach_envelope() -- PLUS "
                         "--extra_spawn_distance. The envelope is direction-dependent, so the per-direction cap "
                         "still applies underneath whatever is passed here. Pass 0 to always spawn exactly "
                         "touching instead (which leaves the locomotion policy nothing to walk).")
parser.add_argument("--extra_spawn_distance", type=float, default=1.0,
                    help="Metres added to the whole spawn envelope (both the per-direction kinematic reach cap and "
                         "the global --spawn_gap default), i.e. how much farther out than the random-joint-vel "
                         "scripts' spawn space the object may land. This is the walking room: at 0 this script "
                         "spawns exactly like scripts/random_joint_vel/play_Anymal.py and the robot is already "
                         "within a leg's reach before it takes a step.")
parser.add_argument("--episode_length_s", type=float, default=6.0,
                    help="Per-episode timeout (s). Longer than the task cfg's own 4 s default because an episode "
                         "here has to cover the walk-in distance (up to reach + --extra_spawn_distance) before a "
                         "contact can happen at all.")
parser.add_argument("--vel_x_range", type=float, nargs=2, default=(0.5, 1.0), metavar=("MIN", "MAX"),
                    help="Approach SPEED range (m/s) sampled once per episode. It is the magnitude of the (vx, vy) "
                         "command; its direction is the object's bearing in the robot's own frame (see "
                         "_resample_vel_commands), which is only straight forward when --spawn_yaw_jitter is 0.")
parser.add_argument("--vel_y_max", type=float, default=0.15,
                    help="Lateral (vy) velocity command bound (m/s): sampled per episode in [-v, +v]. Kept small so "
                         "the robot still reaches the object it is aimed at, while varying the approach line.")
parser.add_argument("--vel_yaw_max", type=float, default=0.15,
                    help="Yaw-rate (wz) command bound (rad/s): sampled per episode in [-w, +w]. Same reasoning as "
                         "--vel_y_max -- enough to vary which part of the object is hit, not enough to walk past it.")
parser.add_argument("--spawn_yaw_jitter", type=float, default=180.0,
                    help="Max random deviation (degrees) of the robot's spawn heading from facing the object, "
                         "sampled per episode in [-j, +j]. The velocity command is rotated by the same amount into "
                         "the robot's frame, so the robot still walks AT the object -- it just does so sideways / "
                         "backwards / diagonally, which is what spreads contacts over body parts other than the "
                         "front legs. 180 = uniformly random heading; 0 = the old always-facing spawn.")
parser.add_argument("--vel_lateral_max", type=float, default=0.6,
                    help="Cap (m/s) on the strafing (vy) component of that rotated command. A heading far off the "
                         "object's bearing makes the command mostly lateral, and the blind locomotion policy "
                         "tracks sideways commands worse than forward ones; the whole (vx, vy) vector is scaled "
                         "down together (direction preserved) so the approach line stays aimed at the object.")
parser.add_argument("--env_spacing", type=float, default=None,
                    help="Distance (m) between env origins in the cloned grid. Defaults to the env cfg's "
                         "2.5 m, which is fine for data gathering but puts the neighbouring envs' objects "
                         "in shot when filming -- --record raises it to 30 m unless overridden here.")

matte_capture.add_args(parser)
# Real-time (RTX) rendering by default here; pass --cap_renderer pt for path-traced frames with alpha.
parser.set_defaults(cap_renderer="rt")

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# --object NAME -> --usd_path, resolved before the app launches so a typo fails fast.
object_lookup.apply(args_cli)

if args_cli.video or args_cli.record:
    args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import time
import torch

from isaaclab.envs import ManagerBasedRLEnv

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from source.ContactSampler.ContactSampler.tasks.manager_based.contactsampler import mdp
from source.ContactSampler.ContactSampler.tasks.manager_based.contactsampler.mdp import stage_log_for_background_parse, resolve_kit_log_file
from source.ContactSampler.ContactSampler.tasks.manager_based.contactsampler.AnymalC_contactsampler_env_cfg import (
    NavigationEnvCfg_PLAY,
)

# ──────────────────────────────────────────────────────────────────────────────
# OBB helpers (shared logic with play_RF.py / scripts/rsl_rl/play_Anymal.py)
# ──────────────────────────────────────────────────────────────────────────────

def generate_touching_poses(env, obb_robot, obb_object, num_poses, gap: float = 0.0,
                             reach_angles: np.ndarray = None, reach_radii: np.ndarray = None,
                             robot_yaw_offset: torch.Tensor = None):
    """
    Returns (num_poses, 7) tensor [x, y, z, qw, qx, qy, qz].

    Each pose is the position/orientation of the OBJECT such that the two
    axis-aligned rectangles (robot at origin, object randomly rotated) are
    just touching (the MINIMUM -- gap=0), plus up to `gap` metres of extra
    clearance extended radially outward along the same approach ray (the
    MAXIMUM, if `reach_angles`/`reach_radii` are given -- see
    compute_reach_envelope() -- additionally capped so the object's NEAR
    SURFACE never ends up farther from the robot's root than that specific
    direction's feet can actually reach; same construction as
    play_H1_IKPO.py's generate_touching_poses()). Negate x/y to get the robot
    spawn position when the object is fixed at the origin.

    `robot_yaw_offset` (per-pose radians, optional) is how far the robot's spawn yaw is
    turned away from the approach ray, i.e. from facing the object -- see
    --spawn_yaw_jitter. When given, the robot's rectangle is rotated with it (its own face
    normals and support distances follow, the same construction as the object's) instead of
    being treated as axis-aligned, and the per-direction reach cap is read at the object's
    bearing in the ROBOT-LOCAL frame (-offset) rather than in world coordinates. Both matter
    once the robot no longer spawns nose-on to the ray: without them a yawed robot can end up
    overlapping the object at gap=0.
    """
    w1 = float(obb_robot["width"])
    h1 = float(obb_robot["height"])

    w2 = float(obb_object["width"])
    h2 = float(obb_object["height"])
    r2 = float(obb_object.get("angle_offset", 0.0))

    random_rotations = torch.rand(num_poses, device=env.device) * 2 * math.pi
    thetas = r2 + random_rotations

    # ── Approach direction: sample a point UNIFORMLY along the object OBB
    # perimeter (by arc length), not a uniform angle.  Sampling a uniform angle
    # and casting a ray from the object centre piles contacts up wherever the
    # rectangle is "seen" under a wide angular slice (mid-faces) and starves the
    # corners — a ~3x non-uniform density.  Picking a uniform perimeter point and
    # using the centre→point ray as the approach direction spreads the spawn
    # touch-points evenly over the four faces instead.
    perim = 2.0 * (w2 + h2)
    sarc  = torch.rand(num_poses, device=env.device) * perim
    # local (object-frame) perimeter point, half-extents (w2/2, h2/2), starting
    # at (+w2/2, -h2/2) going CCW: right → top → left → bottom face.
    px = torch.empty(num_poses, device=env.device)
    py = torch.empty(num_poses, device=env.device)
    e_right = sarc < h2
    e_top   = (sarc >= h2) & (sarc < h2 + w2)
    e_left  = (sarc >= h2 + w2) & (sarc < 2 * h2 + w2)
    e_bot   = sarc >= 2 * h2 + w2
    px[e_right] =  w2 / 2.0;                 py[e_right] = -h2 / 2.0 + sarc[e_right]
    px[e_top]   =  w2 / 2.0 - (sarc[e_top] - h2);              py[e_top] = h2 / 2.0
    px[e_left]  = -w2 / 2.0;                 py[e_left]  =  h2 / 2.0 - (sarc[e_left] - h2 - w2)
    px[e_bot]   = -w2 / 2.0 + (sarc[e_bot] - 2 * h2 - w2);     py[e_bot] = -h2 / 2.0
    # rotate the local perimeter point into world frame by the object yaw, then
    # the unit centre→point ray is the approach direction (rx, ry).
    ct, st = torch.cos(thetas), torch.sin(thetas)
    wx = ct * px - st * py
    wy = st * px + ct * py
    wnorm = torch.sqrt(wx * wx + wy * wy).clamp(min=1e-9)
    rx = (wx / wnorm).unsqueeze(1)
    ry = (wy / wnorm).unsqueeze(1)

    c = torch.cos(thetas).unsqueeze(1)
    s = torch.sin(thetas).unsqueeze(1)

    # Robot rectangle: axis-aligned unless a spawn-yaw offset says otherwise, in which case it
    # sits at phi = (approach-ray bearing) + offset and gets the same cos/sin treatment as the
    # object below.
    if robot_yaw_offset is not None:
        phi = torch.atan2(ry.squeeze(1), rx.squeeze(1)) + robot_yaw_offset
        cp = torch.cos(phi).unsqueeze(1)
        sp = torch.sin(phi).unsqueeze(1)
        n1_x = torch.cat([cp, -sp, -cp, sp], dim=1)
        n1_y = torch.cat([sp, cp, -sp, -cp], dim=1)
    else:
        cp = sp = None
        n1_x = torch.tensor([[1.0, 0.0, -1.0, 0.0]], device=env.device).expand(num_poses, -1)
        n1_y = torch.tensor([[0.0, 1.0, 0.0, -1.0]], device=env.device).expand(num_poses, -1)
    n2_x = torch.cat([c, -s, -c, s], dim=1)
    n2_y = torch.cat([s, c, -s, -c], dim=1)
    nx = torch.cat([n1_x, n2_x], dim=1)
    ny = torch.cat([n1_y, n2_y], dim=1)

    dot = rx * nx + ry * ny
    dot_safe = torch.where(dot > 1e-6, dot, torch.tensor(1.0, device=env.device))
    if cp is not None:
        s1 = (w1 * torch.abs(nx * cp + ny * sp) + h1 * torch.abs(-nx * sp + ny * cp)) / 2.0
    else:
        s1 = (w1 * torch.abs(nx) + h1 * torch.abs(ny)) / 2.0
    s2 = (w2 * torch.abs(nx * c + ny * s) + h2 * torch.abs(-nx * s + ny * c)) / 2.0
    d = s1 + s2
    raw_t = d / dot_safe
    t = torch.where(dot > 1e-6, raw_t, torch.tensor(float("inf"), device=env.device))
    min_t, _ = torch.min(t, dim=1)

    ray_x = rx.squeeze(1)
    ray_y = ry.squeeze(1)
    touching_dist = min_t          # dist from robot root to the OBJECT CENTRE at gap=0 (touching)
    x = ray_x * touching_dist
    y = ray_y * touching_dist

    # ── Radial gap: push the (already-touching) object outward along the same approach ray by
    # up to `gap` metres, capped per-direction by reach_angles/reach_radii if given (see
    # compute_reach_envelope()) -- same construction as play_H1_IKPO.py's version. What must stay
    # within reach is the object's NEAR surface (facing back down the ray), not its centre --
    # touching_dist - s2_ray (s2_ray: the object's own support distance along the ray) approximates
    # that near-surface distance at gap=0, so the extra room available is (reach at this angle)
    # minus that already-consumed distance, same approximation play_H1_IKPO.py's version uses.
    if gap > 0.0:
        ray_c = c.squeeze(1)
        ray_s = s.squeeze(1)
        s2_ray = (w2 * torch.abs(ray_x * ray_c + ray_y * ray_s)
                  + h2 * torch.abs(-ray_x * ray_s + ray_y * ray_c)) / 2.0
        if reach_angles is not None:
            # The envelope is robot-root-LOCAL, so it must be read at the object's bearing in that
            # frame: -offset (0 = dead ahead) when the spawn yaw is known, else the world-frame ray.
            if robot_yaw_offset is not None:
                theta_place = (-robot_yaw_offset).cpu().numpy()
            else:
                theta_place = torch.atan2(ray_y, ray_x).cpu().numpy()
            r_max_np = np.interp(theta_place, reach_angles, reach_radii, period=2 * math.pi)
            r_max = torch.as_tensor(r_max_np, device=env.device, dtype=x.dtype)
            max_extra = torch.clamp(r_max - touching_dist + s2_ray, min=0.0).clamp(max=gap)
        else:
            max_extra = torch.full_like(touching_dist, gap)
        # Sampled per POSE (not once for the whole call) so envs resetting in the same batch
        # don't all end up sharing the exact same clearance.
        extra = torch.rand(num_poses, device=env.device) * max_extra
        x = x + ray_x * extra
        y = y + ray_y * extra

    z = torch.zeros(num_poses, device=env.device)
    qw = torch.cos(thetas / 2.0)
    qx = torch.zeros(num_poses, device=env.device)
    qy = torch.zeros(num_poses, device=env.device)
    qz = torch.sin(thetas / 2.0)
    return torch.stack([x, y, z, qw, qx, qy, qz], dim=1)


def get_usd_local_obb(usd_path: str, target_prim: str = None, margin: float = 0.01, force_angle: bool = False):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(usd_path)
    if not stage:
        print(f"[ERROR] Could not open stage at {usd_path}")
        return None

    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    time_code = Usd.TimeCode.Default()
    all_points = []

    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            if target_prim and target_prim not in str(prim.GetPath()):
                continue
            mesh = UsdGeom.Mesh(prim)
            points = mesh.GetPointsAttr().Get()
            if points:
                xformable = UsdGeom.Xformable(prim)
                transform_matrix = np.array(xformable.ComputeLocalToWorldTransform(time_code))
                points_np = np.array(points)
                points_homo = np.column_stack((points_np, np.ones(len(points_np))))
                points_world_homo = points_homo @ transform_matrix
                matrix_scale = np.linalg.norm(transform_matrix[0, :3])
                scale_factor = meters_per_unit
                if meters_per_unit < 1.0 and np.isclose(matrix_scale, meters_per_unit, atol=1e-3):
                    scale_factor = 1.0
                all_points.append(points_world_homo[:, :3] * scale_factor)

    if not all_points:
        return None

    pts = np.vstack(all_points)
    obj_height = float(np.max(pts[:, 2]) - np.min(pts[:, 2]))
    pts_2d = pts[:, :2]

    z_min = float(np.min(pts[:, 2]))

    if force_angle:
        b_min, b_max = np.min(pts_2d, axis=0), np.max(pts_2d, axis=0)
        centroid = (b_min + b_max) / 2.0
        return {
            "centroid": centroid,
            "angle_offset": 0.0,
            "rotation_matrix": np.eye(2),
            "width": float(b_max[0] - b_min[0]) + 2 * margin,
            "height": float(b_max[1] - b_min[1]) + 2 * margin,
            "object_height": obj_height,
            "z_min": z_min,
        }

    hull = ConvexHull(pts_2d)
    hull_pts = pts_2d[hull.vertices]
    min_area = float("inf")
    best_obb = {}
    epsilon = 1e-5

    for i in range(len(hull_pts)):
        p1, p2 = hull_pts[i], hull_pts[(i + 1) % len(hull_pts)]
        angle = np.arctan2(p2[1] - p1[1], p2[0] - p1[0])
        if angle > np.pi / 2:
            angle -= np.pi
        elif angle < -np.pi / 2:
            angle += np.pi

        R = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        rot_pts = pts_2d @ R.T
        b_min, b_max = np.min(rot_pts, axis=0), np.max(rot_pts, axis=0)
        area = (b_max[0] - b_min[0]) * (b_max[1] - b_min[1])
        is_smaller = area < (min_area - epsilon)
        is_tied = abs(area - min_area) <= epsilon
        is_better = is_tied and best_obb and abs(angle) < abs(best_obb.get("angle_offset", float("inf")))

        if is_smaller or is_better:
            min_area = area
            c_rot = (b_min + b_max) / 2.0
            best_obb = {
                "centroid": c_rot @ R,
                "angle_offset": angle,
                "rotation_matrix": R,
                "width": float(b_max[0] - b_min[0]) + 2 * margin,
                "height": float(b_max[1] - b_min[1]) + 2 * margin,
                "object_height": obj_height,
                "z_min": z_min,
            }

    print(f"[OBB] {os.path.basename(usd_path)}: w={best_obb['width']:.3f}, h={best_obb['height']:.3f}, "
          f"angle={np.degrees(best_obb['angle_offset']):.1f}°, z_min={z_min:.3f}m")
    return best_obb


def _compute_robot_obb(raw_env) -> dict:
    """Derive Anymal's 2D footprint OBB from live body positions (no USD needed)."""
    body_pos = raw_env.scene["robot"].data.body_pos_w   # [B, num_bodies, 3]
    root_xy = raw_env.scene["robot"].data.root_pos_w[0, :2].cpu().numpy()
    xy = body_pos[0, :, :2].cpu().numpy() - root_xy     # relative to robot centre
    w = float(xy[:, 0].max() - xy[:, 0].min())
    h = float(xy[:, 1].max() - xy[:, 1].min())
    print(f"[OBB] Anymal footprint: w={w:.3f}, h={h:.3f}")
    return {
        "centroid": np.array([0.0, 0.0]),
        "angle_offset": 0.0,
        "rotation_matrix": np.eye(2),
        "width": w,
        "height": h,
    }


FOOT_LINKS = ["LF_FOOT", "RF_FOOT", "LH_FOOT", "RH_FOOT"]


def compute_reach_envelope(raw_env, pos_limits: torch.Tensor, foot_body_idx: torch.Tensor,
                            num_bins: int = 72, num_batches: int = 30):
    """Empirical, per-angle max-reach envelope (robot-root-local X/Y), built the same way
    play_H1_IKPO.py's compute_reach_envelope() does: writing random joint configurations --
    uniform within each joint's own soft position limits -- via reset_to() and reading back the
    resulting FOOT positions (Anymal's analogue of H1's ankle/elbow tip links -- there's no arm/
    pelvis-tip distinction for a quadruped, just four legs whose feet are what can plausibly reach
    out and touch something).

    Real forward kinematics through the actual articulation, not an analytic model -- this
    directly captures whatever asymmetric reach the HAA/HFE/KFE joint limits produce per leg
    (e.g. a leg likely can't fold as far in under the belly as it can splay outward), without
    having to guess it from the joint conventions by hand.

    Exploits num_envs as a parallel batch of independent probe configurations per reset_to() call
    -- cheap, since this is a kinematics-only write (no physics stepping).

    Returns (bin_centers, bin_max_radius): both (num_bins,) numpy arrays spanning [-pi, pi).
    """
    robot = raw_env.scene["robot"]
    aff_object = raw_env.scene["aff_object"]
    device = raw_env.device
    num_envs = raw_env.num_envs

    canonical_root = robot.data.default_root_state[:, 0:7].clone()
    zero_root_vel = torch.zeros((num_envs, 6), device=device)
    default_obj_pose = aff_object.data.default_root_state[:, 0:7].clone()
    zero_obj_vel = torch.zeros((num_envs, 6), device=device)

    lower = pos_limits[..., 0]  # (num_envs, num_joints)
    upper = pos_limits[..., 1]
    all_ids = torch.arange(num_envs, device=device)

    points = []
    # torch.no_grad(), NOT inference_mode: inference_mode would permanently taint the robot/
    # object data buffers this reset_to() writes into as PyTorch "inference tensors" -- any
    # later in-place write to them (e.g. the REAL reset_to() calls _apply_close_spawn() makes
    # in the main loop, outside inference_mode) then hard-crashes with "Inplace update to
    # inference tensor outside InferenceMode is not allowed". Same reasoning play_H1_IKPO.py's
    # own compute_reach_envelope() and its warm-up step already rely on.
    with torch.no_grad():
        for _ in range(num_batches):
            probe_joints = lower + torch.rand(num_envs, lower.shape[1], device=device) * (upper - lower)

            reset_state = {
                "articulation": {
                    "robot": {
                        "root_pose": canonical_root,
                        "root_velocity": zero_root_vel,
                        "joint_position": probe_joints,
                        "joint_velocity": torch.zeros_like(probe_joints),
                    }
                },
                "rigid_object": {
                    "aff_object": {"root_pose": default_obj_pose, "root_velocity": zero_obj_vel},
                },
                "deformable_object": {},
                "gripper": {},
            }
            raw_env.reset_to(reset_state, env_ids=all_ids, is_relative=True)

            root_pos = robot.data.root_pos_w[:, 0:2]                    # (num_envs, 2)
            foot_pos = robot.data.body_pos_w[:, foot_body_idx, 0:2]     # (num_envs, 4, 2)
            rel = (foot_pos - root_pos.unsqueeze(1)).reshape(-1, 2)     # (num_envs*4, 2)
            points.append(rel.cpu().numpy())

    pts = np.concatenate(points, axis=0)
    angles = np.arctan2(pts[:, 1], pts[:, 0])
    radii = np.linalg.norm(pts, axis=1)

    bin_edges = np.linspace(-math.pi, math.pi, num_bins + 1)
    bin_idx = np.clip(np.digitize(angles, bin_edges) - 1, 0, num_bins - 1)
    bin_max = np.zeros(num_bins)
    bin_has_data = np.zeros(num_bins, dtype=bool)
    for b in range(num_bins):
        mask = bin_idx == b
        if mask.any():
            bin_max[b] = radii[mask].max()
            bin_has_data[b] = True

    if not bin_has_data.any():
        raise RuntimeError("[ERROR] Reach-envelope sweep produced no samples at all.")
    # Fill any under-sampled (empty) angular bins from the nearest non-empty one, so a sparse
    # patch reads as "about as far as its neighbour reaches" rather than literal zero.
    if not bin_has_data.all():
        have = np.nonzero(bin_has_data)[0]
        for b in np.nonzero(~bin_has_data)[0]:
            nearest = have[np.argmin(np.minimum(np.abs(have - b), num_bins - np.abs(have - b)))]
            bin_max[b] = bin_max[nearest]

    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    return bin_centers, bin_max


# ──────────────────────────────────────────────────────────────────────────────
# OBB-based reset (no goal / navigation logic — the robot just spawns a short walk
# away from the object at a random heading and the locomotion policy, commanded in
# the robot's own frame, walks it in)
# ──────────────────────────────────────────────────────────────────────────────

def _apply_close_spawn(raw_env, reset_ids: torch.Tensor, obj_obb: dict, robot_obb: dict, spawn_gap: float,
                        reach_angles: np.ndarray = None, reach_radii: np.ndarray = None,
                        yaw_offset: torch.Tensor = None, capture=None):
    """
    For each env in reset_ids:
      - Object: placed at centre (0,0) with random yaw
      - Robot:  placed at the OBB touch-point on a random side (-spawn_x, -spawn_y), yawed to the
                object's bearing PLUS a random offset of up to --spawn_yaw_jitter (so it is not
                always nose-on), at most `spawn_gap` metres away from actually touching, further
                capped per-direction by `reach_angles`/`reach_radii` -- which this script passes
                as the kinematic reach envelope PLUS --extra_spawn_distance of walking room, not
                the bare envelope the random-joint-vel script passes.

    The sampled offsets are written into `yaw_offset` (a [num_envs] buffer owned by main()) so
    _resample_vel_commands() can rotate each episode's velocity command by the same amount and
    keep the walk aimed at the object.
    """
    num = len(reset_ids)
    device = raw_env.device

    # Per-episode heading offset from "facing the object", in [-jitter, +jitter].
    jitter = math.radians(args_cli.spawn_yaw_jitter)
    offsets = (torch.rand(num, device=device) * 2.0 - 1.0) * jitter
    if yaw_offset is not None:
        yaw_offset[reset_ids] = offsets

    # generate_touching_poses returns where the OBJECT would sit relative to
    # a robot at the origin.  We invert this: object stays at (0,0), robot
    # moves to (-spawn_x, -spawn_y). That is a pure translation of the same geometry, so with
    # --record the robot-behind-object test can run in the robot-at-origin frame, and spawns
    # that would hide the robot behind the object from the camera are redrawn.
    def _sample(idx):
        return generate_touching_poses(raw_env, robot_obb, obj_obb, len(idx), gap=spawn_gap,
                                       reach_angles=reach_angles, reach_radii=reach_radii,
                                       robot_yaw_offset=offsets[idx])
    if capture is not None:
        spawn_poses = capture.sample_visible_spawns(_sample, num, torch.zeros(num, 2, device=device))
    else:
        spawn_poses = _sample(torch.arange(num, device=device))
    spawn_xy = spawn_poses[:, :2]                        # [num, 2]

    # Direction from robot spawn toward object centre = normalised +spawn_xy; the robot faces
    # that bearing turned by its own random offset.
    yaw_to_obj = torch.atan2(spawn_xy[:, 1], spawn_xy[:, 0])
    yaw_robot = yaw_to_obj + offsets

    # ── Robot state ──
    # Start from defaults so z-height, joint defaults, etc. are correct
    robot_state = raw_env.scene["robot"].data.default_root_state[reset_ids].clone()
    robot_state[:, 0] = -spawn_xy[:, 0]                  # x
    robot_state[:, 1] = -spawn_xy[:, 1]                  # y
    # robot_state[:, 2] preserved from defaults (Anymal C ≈ 0.5 m above ground)
    robot_state[:, 3] = torch.cos(yaw_robot / 2)         # qw
    robot_state[:, 4] = 0.0                               # qx
    robot_state[:, 5] = 0.0                               # qy
    robot_state[:, 6] = torch.sin(yaw_robot / 2)         # qz

    # ── Object state: centre (0,0) with proper z so the bottom sits at +1cm above ground ──
    # z_min is the lowest point of the object in USD local frame (metres).
    # Placing the origin at (-z_min + 0.01) ensures the geometry bottom is 1 cm above z=0.
    z_min = obj_obb.get("z_min", 0.0)
    obj_z = max(-z_min + 0.01, 0.01)          # always at least 1 cm above ground

    obj_state = torch.zeros(num, 7, device=device)
    obj_state[:, 2] = obj_z
    obj_state[:, 3:7] = spawn_poses[:, 3:7]              # quat encodes yaw

    default_joints = raw_env.scene["robot"].data.default_joint_pos[reset_ids].clone()

    raw_env.reset_to(
        {
            "articulation": {
                "robot": {
                    "root_pose":      robot_state[:, :7],
                    "root_velocity":  torch.zeros(num, 6, device=device),
                    "joint_position": default_joints,
                    "joint_velocity": torch.zeros_like(default_joints),
                }
            },
            "rigid_object": {
                "aff_object": {
                    "root_pose":     obj_state,
                    "root_velocity": torch.zeros(num, 6, device=device),
                }
            },
            "deformable_object": {},
            "gripper": {},
        },
        env_ids=reset_ids,
        is_relative=True,
    )

    # ── Clear per-episode contact tracking so stale flags don't cause
    #    spurious immediate re-termination at the start of the new episode ──
    if hasattr(raw_env, "contact_in_episode"):
        raw_env.contact_in_episode[reset_ids] = False


def _resample_vel_commands(vel_cmd: torch.Tensor, reset_ids: torch.Tensor, yaw_offset: torch.Tensor = None):
    """Sample a fresh base-velocity command (vx, vy, wz) per env (in-place), held constant for
    the whole episode -- the locomotion-mode analogue of the random-joint-vel scripts'
    per-episode random joint velocity targets.

    The command is fed straight to the task's PreTrainedPolicyAction, i.e. it IS the raw action:
    the ANYmal-C blind locomotion policy tracks it at its own 50 Hz low-level rate while this
    script only re-issues it once per env step. It is a BODY-frame command, so it is built as
    (speed x the object's bearing in the robot's own frame): that bearing is -yaw_offset, the
    negated spawn-heading offset _apply_close_spawn() drew, and is 0 -- pure forward, the old
    behaviour -- only when --spawn_yaw_jitter is 0. vy/wz still get small perturbations on top,
    so the approach line and the struck face vary without the robot missing the object entirely.
    """
    num = len(reset_ids)
    device = vel_cmd.device
    vx_min, vx_max = args_cli.vel_x_range
    speed = vx_min + torch.rand(num, device=device) * (vx_max - vx_min)
    bearing = -yaw_offset[reset_ids] if yaw_offset is not None else torch.zeros(num, device=device)
    vx = speed * torch.cos(bearing)
    vy = speed * torch.sin(bearing)
    # Keep the strafing component inside what the blind policy tracks well by scaling the WHOLE
    # vector (the robot then walks at the object slower, rather than off to one side of it).
    scale = torch.clamp(args_cli.vel_lateral_max / vy.abs().clamp(min=1e-6), max=1.0)
    vel_cmd[reset_ids, 0] = vx * scale
    vel_cmd[reset_ids, 1] = vy * scale + (torch.rand(num, device=device) * 2.0 - 1.0) * args_cli.vel_y_max
    vel_cmd[reset_ids, 2] = (torch.rand(num, device=device) * 2.0 - 1.0) * args_cli.vel_yaw_max


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    # No gym task id / Hydra config resolution — the env cfg is imported and instantiated
    # directly (its __post_init__ sets up the scene, contact sensors, actions, etc.).
    env_cfg = NavigationEnvCfg_PLAY()
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.seed = random.seed()
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # NOTE: env_cfg.actions is deliberately left ALONE here (unlike the random-joint-vel script,
    # which swaps in a direct JointPositionAction). The task's own PreTrainedPolicyActionCfg —
    # the ANYmal-C blind locomotion policy, action = (vx, vy, wz) base velocity command — is
    # exactly what this gather mode is supposed to be driving.

    # Give an episode enough time to actually cover the walk-in distance before timing out; the
    # cfg's own 4 s is sized for a robot that starts within one leg's reach of the object.
    env_cfg.episode_length_s = args_cli.episode_length_s

    # Filming needs the envs far enough apart that no neighbouring env's object (or robot)
    # drifts into shot. Spacing only moves the env origins; spawning is env-local.
    if args_cli.env_spacing is not None:
        env_cfg.scene.env_spacing = args_cli.env_spacing
    elif args_cli.record:
        env_cfg.scene.env_spacing = 30.0
        print(f"[INFO] --record: env_spacing raised to {env_cfg.scene.env_spacing} m so neighbouring "
              f"envs stay out of frame (override with --env_spacing).")

    # The navigation cfg steps at decimation = low-level decimation x 5 (0.1 s per env.step()),
    # i.e. 10 Hz -- too coarse to film at 24 fps (MatteCapture can take at most one frame per
    # step, so the footage would play back 2.4x too fast). Filming drops it to sim.render_interval
    # (0.02 s). The locomotion policy is unaffected: PreTrainedPolicyAction counts PHYSICS steps
    # across env steps, so it still runs every low_level_decimation sim steps (50 Hz), and the
    # velocity command it tracks is re-issued unchanged every env step.
    if args_cli.record and env_cfg.decimation != env_cfg.sim.render_interval:
        print(f"[INFO] --record: decimation {env_cfg.decimation} -> {env_cfg.sim.render_interval} "
              f"(env step {env_cfg.decimation * env_cfg.sim.dt:.3f}s -> "
              f"{env_cfg.sim.render_interval * env_cfg.sim.dt:.3f}s) so frames can land at --video_fps.")
        env_cfg.decimation = env_cfg.sim.render_interval

    # The navigation cfg's pose_command draws its goal arrow into the scene; it has no meaning
    # here (no navigation) and would show up in the footage.
    if args_cli.record:
        env_cfg.commands.pose_command.debug_vis = False

    if args_cli.record and args_cli.usd_path is None:
        args_cli.usd_path = RECORD_DEFAULT_USD
        print(f"[INFO] --record: defaulting --usd_path to {args_cli.usd_path}")

    # ── Object USD ──
    if args_cli.usd_path is not None:
        env_cfg.usd_path = args_cli.usd_path
        env_cfg.scene.aff_object.spawn.usd_path = args_cli.usd_path
        env_cfg.scene.aff_object.usd_path = args_cli.usd_path

    # Object OBB must be computed before the sim starts (needs USD file)
    usd_for_obb = args_cli.usd_path or env_cfg.usd_path
    obj_obb = get_usd_local_obb(usd_for_obb)
    if obj_obb is None:
        raise RuntimeError(f"[ERROR] Could not compute OBB from USD: {usd_for_obb}")

    # ── Environment ──
    env = ManagerBasedRLEnv(cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    env = RslRlVecEnvWrapper(env, clip_actions=None)

    raw_env = env.unwrapped
    dt = raw_env.step_dt

    # ── Contact logger ──
    # Same window as the random-joint-vel run this mode is meant to be compared against:
    # step_decimation=2 at the env's 0.1 s step_dt = 0.2 s spacing, history_length=5 = 1.0 s.
    # step_decimation is expressed as that 0.2 s slot spacing so the history window stays 1.0 s
    # when --record shortens the env step.
    # gather_mode="locomotion" is stamped into every logged touch and, via parse_log.py, into
    # metadata.csv's gather_mode column.
    contact_logger = mdp.ContactLogger(
        raw_env, buffer_size=300, history_length=5, step_decimation=max(1, round(0.2 / dt)),
        gather_mode="locomotion",
    )

    # ── Warm-up: one zero-velocity-command step (the locomotion policy just holds a stand)
    #    to populate body positions ──
    with torch.no_grad():
        env.step(torch.zeros(env.num_envs, 3, device=raw_env.device))
    robot_obb = _compute_robot_obb(raw_env)

    # Per-joint position limits [lower, upper] (rad), only needed to drive the reach-envelope
    # FK sweep below (the locomotion policy handles the joints itself from here on).
    pos_limits = raw_env.scene["robot"].data.soft_joint_pos_limits.clone()

    # ── Kinematic reach envelope: the random-joint-vel scripts' spawn ceiling. Here it is only
    # the BASE of the ceiling — --extra_spawn_distance is added on top (see below) so the robot
    # spawns with walking room instead of already-in-reach.
    body_names = raw_env.scene["robot"].data.body_names
    foot_body_idx = torch.tensor([body_names.index(n) for n in FOOT_LINKS], device=raw_env.device, dtype=torch.long)
    print(f"[INFO] Sweeping kinematic reach envelope ({raw_env.num_envs} probes/batch)...")
    reach_angles, reach_radii = compute_reach_envelope(raw_env, pos_limits, foot_body_idx)
    print(f"[INFO] Kinematic reach envelope: front={np.interp(0.0, reach_angles, reach_radii):.3f}m, "
          f"back={np.interp(math.pi, reach_angles, reach_radii, period=2 * math.pi):.3f}m, "
          f"left={np.interp(math.pi / 2, reach_angles, reach_radii, period=2 * math.pi):.3f}m, "
          f"right={np.interp(-math.pi / 2, reach_angles, reach_radii, period=2 * math.pi):.3f}m, "
          f"max={reach_radii.max():.3f}m")

    # Push the whole envelope out by --extra_spawn_distance. Note this has to be added to the
    # PER-DIRECTION radii, not just to `spawn_gap`: generate_touching_poses() caps each pose's
    # extra clearance at (reach at that bearing) first and only then clamps to `spawn_gap`, so
    # raising spawn_gap alone would change nothing at all.
    spawn_reach_radii = reach_radii + args_cli.extra_spawn_distance
    print(f"[INFO] Spawn envelope = reach + {args_cli.extra_spawn_distance:.3f}m walking room "
          f"(max={spawn_reach_radii.max():.3f}m)")

    if args_cli.spawn_gap is None:
        spawn_gap = float(spawn_reach_radii.max())
    else:
        spawn_gap = min(args_cli.spawn_gap, float(spawn_reach_radii.max()))
        if args_cli.spawn_gap > spawn_reach_radii.max():
            print(f"[WARNING] --spawn_gap={args_cli.spawn_gap:.3f}m exceeds the farthest the object may spawn in "
                  f"any direction ({spawn_reach_radii.max():.3f}m); clamping to it. The per-direction envelope "
                  f"above still applies underneath this.")
    print(f"[INFO] Effective spawn_gap: {spawn_gap:.3f}m (per-direction envelope applies on top of this)")

    # ── Initial OBB spawn + velocity commands for all envs ──
    all_ids = torch.arange(env.num_envs, device=raw_env.device)
    # Per-env spawn-heading offset from "facing the object" (rad); written by _apply_close_spawn()
    # and read back by _resample_vel_commands() to aim that episode's velocity command.
    yaw_offset = torch.zeros(env.num_envs, device=raw_env.device)
    print(f"[INFO] Spawn heading jitter: +/-{args_cli.spawn_yaw_jitter:.1f} deg off facing the object "
          f"(strafe cap {args_cli.vel_lateral_max:.2f} m/s)")
    # ── Transparent-background capture rig (no-op without --record) ───────────
    # Matte ground + per-env cameras parked in each env's OBJECT frame. Apart from redrawing
    # spawns that would hide the robot behind the object, it leaves spawning, velocity
    # commands, contact logging and resets alone.
    capture = matte_capture.MatteCapture(raw_env, args_cli, obj_obb, tag="anymal_locomotion")

    _apply_close_spawn(raw_env, all_ids, obj_obb, robot_obb, spawn_gap, reach_angles, spawn_reach_radii,
                       yaw_offset=yaw_offset, capture=capture)
    vel_cmd = torch.zeros(env.num_envs, 3, device=raw_env.device)
    _resample_vel_commands(vel_cmd, all_ids, yaw_offset)

    # Objects are now at their first touching poses: frame them.
    capture.place_cameras()
    # Render settings get partially reset while the renderer initialises, so re-assert them
    # once the first frames have been pumped.
    capture.apply_render_settings()

    total_contacts = 0
    CONTACT_THRESHOLD = args_cli.contacts_to_generate

    # Every env is already mid-episode-1 from the initial spawn above; each subsequent respawn
    # (contact or timeout) below starts a fresh one for that env. Logged to metadata.csv so a
    # run's contact YIELD (contacts / episode) is comparable across runs/robots/modes.
    total_episodes = env.num_envs

    # Tails this process's own Kit log for the GPU narrow-phase corruption PhysX emits when a
    # contact/patch buffer overflows ("Scene state is corrupted" / "fail to launch kernel").
    # PhysX keeps emitting garbage contacts on later steps once that fires, and parse_log.py
    # discards them anyway (PHYSX_ERROR_WINDOW_MS), so there is nothing to gain by running the
    # sim out to CONTACT_THRESHOLD past that point.
    corruption_watch = mdp.PhysxCorruptionWatch()

    print(f"[INFO] Simulation started — will run until {CONTACT_THRESHOLD} contacts.")

    # Set once --max_frames worth of footage has been captured (never, without --record).
    capture_done = False

    with tqdm(total=CONTACT_THRESHOLD, desc="Gathering Contacts", maxinterval=1.0) as pbar:
        while (simulation_app.is_running() and total_contacts < CONTACT_THRESHOLD
               and corruption_watch.ok() and not capture_done):
            start_time = time.time()

            with torch.inference_mode():
                # ── Evaluate contacts for THIS step ──
                # envs_to_reset[i] == True  → env i registered a contact and must be respawned
                # (this script never sets spawn_guard_steps, so envs_to_reset == the logger's new
                # envs_logged return here -- counting stays as it was, see ContactLogger.step())
                envs_to_reset, _, envs_logged = contact_logger.step()

                # Which body parts the logged contacts were made with (only needed to sort the
                # capture into per-part clips). Read NOW, before reset_idx() wipes the history.
                contact_parts = matte_capture.contact_parts_from_logger(capture, contact_logger, envs_logged)

                contacts_this_step = int(envs_to_reset.sum().item())
                if contacts_this_step > 0:
                    total_contacts += contacts_this_step
                    pbar.update(contacts_this_step)

                # ── OBB re-spawn the envs that just made contact (also fold in any
                #    envs the env terminated on its own, e.g. time_out / base contact) ──
                reset_mask = envs_to_reset.clone()

                # The episode's velocity command is held constant (resampled below only for envs
                # about to respawn) and re-issued every step: PreTrainedPolicyAction stores it as
                # the low-level policy's `velocity_commands` observation, so it must be present
                # on every step, not just at reset.
                _, _, done, _ = env.step(vel_cmd)

                reset_mask |= done.bool()
                if reset_mask.any():
                    ids = reset_mask.nonzero(as_tuple=True)[0]
                    total_episodes += len(ids)
                    # File each ending episode's frames before the respawn: contact clips go to
                    # contacts/<body_part>/, the rest are dropped (or kept with --keep_no_contact).
                    if capture.enabled and capture.sort_by_contact:
                        reasons = {i: "timeout" for i in ids.tolist() if i not in contact_parts}
                        capture.end_episodes(ids, contact_parts, reasons)
                    _apply_close_spawn(raw_env, ids, obj_obb, robot_obb, spawn_gap, reach_angles,
                                       spawn_reach_radii, yaw_offset=yaw_offset, capture=capture)
                    _resample_vel_commands(vel_cmd, ids, yaw_offset)
                    contact_logger.reset_idx(ids)
                    # Object teleported: re-park those envs' cameras in its new frame.
                    capture.place_cameras(ids)

                # Render + write this step's frames (on the capture cadence) AFTER any respawn,
                # so a frame never shows a camera still aimed at the previous episode's pose.
                capture_done = capture.maybe_capture()

            if args_cli.real_time:
                sleep_time = dt - (time.time() - start_time)
                if sleep_time > 0:
                    time.sleep(sleep_time)

    if total_contacts >= CONTACT_THRESHOLD:
        print(f"\n[INFO] Reached contact threshold of {CONTACT_THRESHOLD}. Exiting...")
    if corruption_watch.tripped:
        print(f"\n[ERROR] PhysX GPU narrow-phase corruption detected (Scene state is corrupted "
              f"/ fail to launch kernel) -- stopping early with {total_contacts} contacts "
              f"gathered before it. Contacts near the error are discarded at parse time "
              f"regardless; this just stops wasting GPU time past it.")
    print(f"[INFO] Ran {total_episodes} episodes total.")

    # Flush any contacts still sitting in the logger buffer
    contact_logger.flush()
    capture.close()
    env.close()

    # ── Parse contact log ──
    if args_cli.record:
        # A capture run films a hand-picked object; folding it into contact_data/ would skew the
        # dataset's per-object sample. Skip the parse handoff entirely.
        print("[INFO] --record: skipping the contact-log parse handoff (capture run, not a "
              "data-gathering run).")
        return
    log_dir = str(cfg["kit_log_dir"])
    try:
        # Ask Kit which log file THIS process is writing instead of scraping the shared log
        # dir for the newest file -- that scrape stole another run's log whenever two
        # simulations overlapped (see pipeline/contact_loop.py --num_workers).
        log_file_path = resolve_kit_log_file(log_dir)
        print(f"[INFO] Using log file: {log_file_path}")
        # Hand off to a background subprocess (see pipeline/contact_loop.py) instead of parsing
        # here, so the next simulation run can start without waiting on this log's parse.
        stage_log_for_background_parse(log_file_path, 0, args_cli.num_envs, num_episodes=total_episodes)
    except Exception as e:
        print(f"[ERROR] Could not locate log file in {log_dir}: {e}")
        raise


if __name__ == "__main__":
    main()
    simulation_app.close()
