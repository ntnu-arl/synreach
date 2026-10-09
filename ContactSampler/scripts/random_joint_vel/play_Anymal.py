# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
Play Anymal with OBB-based spawning very close to the object, driving every leg
joint with an independent random target velocity (clipped to that joint's
actuator velocity limit) instead of a trained locomotion policy. No goal /
navigation logic: the object just spawns right next to the robot and the robot
flails its joints until it makes contact (or the episode times out), then the
object respawns somewhere else around it with a fresh set of random joint
velocities.

Spawning: the ROBOT stays at its default pose and default yaw and the OBJECT is
placed around it at a random rotation -- the same convention (and the same
generate_touching_poses()) play_H1_IKPO.py, play_Jackal.py and play_RF.py use, so
every embodiment sees objects from every bearing. The robot's own OBB is the
MINIMUM clearance (the object always at least touches it), and the robot's own
kinematic FOOT-reach envelope (see compute_reach_envelope() -- an empirical FK
sweep over random leg joint configurations, direction-dependent, e.g. a leg can
splay a foot out much farther to the side than it can reach under the belly) is
the MAXIMUM -- the same "OBB is the floor, reach envelope is the ceiling" spawning
play_H1_IKPO.py and play_RF.py already use, just built from feet instead of arm/
limb tips. --spawn_gap optionally caps this further; see
generate_touching_poses().

Held legs: with every leg flailing the robot nearly always collapses onto its
belly, so in a --hold_legs_prob fraction of episodes 1, 2 or 3 random legs instead
track their spawn joint angles (+/- --hold_legs_noise rad) for the whole episode.

Frozen-base episodes: in a --freeze_base_prob fraction of episodes (default 0.3) the base is
kinematically pinned at --base_height for the whole episode (re-written every PHYSICS substep,
see PinnedBaseJointPositionAction), so contacts are also gathered from a robot that cannot
topple or be shoved. Each logged touch carries a per-contact "base_frozen" flag.

Visualization mode (--freeze_base --single_leg random): the base is welded in place at
--base_height and exactly ONE leg (all 4 in turn at random, or a fixed one) flails per episode
while the other three hold their spawn pose exactly. The object is only spawned where that
leg's own foot-reach envelope can touch its near surface, so episodes aren't wasted on objects
on the far side of the robot. Contacts are tagged gather_mode="random_joint_vel_frozen_base_
single_leg" -- parse them with parse_log.py --contact_data_root <dir> to keep them out of the
dataset. With --record as well, the footage and the parsed contacts land together in the
capture dir (contacts/<body_part>/ clips with --sort_by_contact, contact_pkls/ for the pkls).

Episode length: an env that has not registered a SINGLE contact (its whole
contact-position history still all-NaN, i.e. ContactLogger.step()'s
envs_with_no_contacts_ever) after NO_CONTACT_TIMEOUT_S respawns immediately
instead of running out the env cfg's own 4s time_out -- most episodes never touch
anything, so this is most of the wall-clock cost of a run. Envs that HAVE touched
are deliberately left alone: a touch only gets logged once it has propagated to
the oldest history slot, so cutting those short would throw the contact away.

NOTE: before 2026-08-27 this script did the reverse -- object pinned at the env
origin, robot moved to the touch point and yawed to FACE the object -- so the
object sat dead ahead of the robot in every episode. Contact data collected with
that version is heavily front-biased (front legs ~85% of contacts, hind ~6%) and
is not comparable with data collected after this change.

Usage:
    python ContactSampler/scripts/random_joint_vel/play_Anymal.py \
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
from pathlib import Path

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

parser = argparse.ArgumentParser(description="Play Anymal with OBB-based spawning and random joint velocities.")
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
                         "empirical kinematic reach envelope -- see compute_reach_envelope() -- which is direction"
                         "-dependent (e.g. a leg can splay a foot out much farther to the side than it can reach "
                         "under the belly) rather than a single isotropic distance, so the object never spawns "
                         "farther than that specific direction's legs could plausibly still reach. Pass 0 to "
                         "always spawn exactly touching instead.")
parser.add_argument("--debug_plot", type=str, default=None,
                    help="Path to save a JPG debug plot (robot-root-local XY) of the robot's OBB, its "
                         "empirical kinematic reach envelope, the touching boundary (gap=0), and a "
                         "Monte-Carlo scatter of actual sampled object spawn positions. Saved once, right "
                         "before the sim loop starts. Defaults to '<usd stem>_reach_debug.jpg' next to the "
                         "object's USD file. Pass an empty string to skip saving it.")
parser.add_argument("--env_spacing", type=float, default=None,
                    help="Distance (m) between env origins in the cloned grid. Defaults to the env cfg's "
                         "2.5 m, which is fine for data gathering but puts the neighbouring envs' objects "
                         "in shot when filming -- --record raises it to 30 m unless overridden here.")
parser.add_argument("--hold_legs_prob", type=float, default=0.5,
                    help="Per-episode probability that 1, 2 or 3 legs (count uniform, legs chosen at random) "
                         "are HELD near their spawn joint angles instead of getting random joint velocities. "
                         "With every leg flailing the robot almost always collapses onto its belly; holding "
                         "some legs keeps it partially standing, so contacts are also gathered from upright "
                         "poses. 0 = every leg always random (the old behaviour).")
parser.add_argument("--hold_legs_noise", type=float, default=None,
                    help="Held legs track spawn angle + a per-episode per-joint offset drawn from "
                         "U[-noise, noise] rad, so 'held' legs are close to, not exactly at, the spawn pose. "
                         "Default 0.15, or 0 with --single_leg.")
parser.add_argument("--reanchor_targets", action="store_true", default=False,
                    help="Pre-2026-09-22 behaviour: re-anchor each step's joint target to the CURRENT joint "
                         "position (target = pos + vel*dt). That caps a blocked joint's tracking error at "
                         "vel*dt, so a leg pressed against the object pushes weakly (and 5x weaker under "
                         "--record's shorter step). Default instead accumulates the target, like "
                         "play_H1_IKPO.py, so a blocked joint pushes up to the ANYdrive's 80 N*m.")
parser.add_argument("--freeze_base", action="store_true", default=False,
                    help="Weld the robot base in place (fix_root_link) at --base_height instead of letting it "
                         "fall/tip. For visualization runs.")
parser.add_argument("--freeze_base_prob", type=float, default=0.3,
                    help="Per-episode probability that the base is frozen (kinematically pinned at "
                         "--base_height) instead of free. Ignored with --freeze_base (always frozen). "
                         "0 = never.")
parser.add_argument("--base_height", type=float, default=0.6,
                    help="[--freeze_base / --freeze_base_prob] Root height (m) of a frozen base. 0.6 = ANYmal's nominal standing height, so the "
                         "held feet rest on the ground rather than being pushed into it.")
parser.add_argument("--single_leg", type=str, default=None, choices=["LF", "RF", "LH", "RH", "random"],
                    help="Only this leg moves each episode ('random' = pick one per episode); the other three "
                         "are held. Overrides --hold_legs_prob. Object spawns are restricted to that leg's reach.")

matte_capture.add_args(parser)
# Real-time (RTX) rendering by default here; pass --cap_renderer pt for path-traced frames with alpha.
parser.set_defaults(cap_renderer="rt")

AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# --object NAME -> --usd_path, resolved before the app launches so a typo fails fast.
object_lookup.apply(args_cli)
if args_cli.hold_legs_noise is None:
    args_cli.hold_legs_noise = 0.0 if args_cli.single_leg else 0.15

if args_cli.video or args_cli.record:
    args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import time
import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.mdp import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from source.ContactSampler.ContactSampler.tasks.manager_based.contactsampler import mdp
from source.ContactSampler.ContactSampler.tasks.manager_based.contactsampler.mdp import stage_log_for_background_parse, resolve_kit_log_file
from source.ContactSampler.ContactSampler.tasks.manager_based.contactsampler.AnymalC_contactsampler_env_cfg import (
    NavigationEnvCfg_PLAY,
)


# ──────────────────────────────────────────────────────────────────────────────
# Action override: drive all leg joints with an externally-supplied *position*
# target, instead of the task's trained pre-trained-policy navigation action.
#
# NOTE: ANYmal's leg actuators (ActuatorNetLSTM / "ANYdrive 3") are a learned
# position-tracking model — `compute()` only ever looks at
# (position_target - position) and the current velocity; it has no input for a
# velocity *target* at all (see isaaclab/actuators/actuator_net.py). Driving
# them through JointVelocityActionCfg / set_joint_velocity_target() is
# therefore a silent no-op — the joints never move. To get actual joint
# motion we instead command a moving position target: each env.step we set
# target = current_joint_pos + desired_velocity * step_dt, which is applied
# below in the main loop (`joint_pos_target`, using `RandomJointVelActionsCfg`
# for the transport only — the "raw action" is a literal position, not an
# offset/velocity).
# ──────────────────────────────────────────────────────────────────────────────

class PinnedBaseJointPositionAction(JointPositionAction):
    """JointPositionAction that additionally pins the root of the envs in `pin_ids` to
    `pin_pose` (world frame, (num_envs, 7)) with zero velocity.

    apply_actions() runs once per PHYSICS substep (ManagerBasedEnv.step's decimation loop), not
    once per env.step(), so the pinned base never gets more than one 5 ms substep to move.
    Pinning between env.step()s instead would let it free-fall ~5 cm over the cfg's 0.1 s step
    and then snap back. A real PhysX fixed root (fix_root_link, what --freeze_base uses) can't be
    toggled per env/episode: it is baked in when the articulation is created."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.pin_ids = torch.zeros(0, dtype=torch.long, device=self.device)
        self.pin_pose = None

    def apply_actions(self):
        super().apply_actions()
        if self.pin_ids.numel():
            self._asset.write_root_pose_to_sim(self.pin_pose[self.pin_ids], env_ids=self.pin_ids)
            self._asset.write_root_velocity_to_sim(
                torch.zeros(len(self.pin_ids), 6, device=self.device), env_ids=self.pin_ids)


@configclass
class RandomJointVelActionsCfg:
    """Every action component is a raw target joint position (rad), unscaled."""

    joint_pos: JointPositionActionCfg = JointPositionActionCfg(
        class_type=PinnedBaseJointPositionAction,
        asset_name="robot",
        joint_names=[".*"],
        scale=1.0,
        offset=0.0,
        use_default_offset=False,
    )


# ──────────────────────────────────────────────────────────────────────────────
# OBB helpers (shared logic with play_RF.py / scripts/rsl_rl/play_Anymal.py)
# ──────────────────────────────────────────────────────────────────────────────

def generate_touching_poses(env, obb_robot, obb_object, num_poses, gap: float = 0.0,
                             reach_angles: np.ndarray = None, reach_radii: np.ndarray = None):
    """
    Returns (num_poses, 7) tensor [x, y, z, qw, qx, qy, qz]: the pose of the OBJECT such
    that the (fixed, axis-aligned) robot rectangle and the randomly-rotated object rectangle
    are just touching, plus up to `gap` metres of extra clearance beyond that (radially, along
    the ray from the robot's origin through the touching point). Sampled uniformly by arc
    length along the boundary of the Minkowski sum of the two rectangles (an octagon), not
    uniformly by angle from the origin — angle-uniform sampling over-samples corners/short
    edges and under-samples long edges since equal angle slices sweep unequal boundary length.

    Identical to play_H1_IKPO.py's generate_touching_poses() (and the same construction
    play_Jackal.py / play_RF.py use): the robot sits at the origin at its DEFAULT yaw and the
    object is placed around it, so the returned x/y are robot-root-local and every bearing
    around the robot is sampled evenly.

    reach_angles/reach_radii (both (N,), from compute_reach_envelope()): if given, the extra
    clearance at each sampled point is ADDITIONALLY capped so the object never ends up farther
    from the origin than the robot's FEET can actually reach in that specific direction
    (interpolated over these bins) — e.g. a leg can splay a foot much farther out to the side
    than it can fold one in under the belly. Without these, `gap` alone is applied
    isotropically (equally in every direction).
    """
    device = env.device
    w1 = float(obb_robot["width"])
    h1 = float(obb_robot["height"])
    w2 = float(obb_object["width"])
    h2 = float(obb_object["height"])
    r2 = float(obb_object.get("angle_offset", 0.0))

    # The touching boundary itself (gap=0) is computed first; `gap` is applied afterwards as a
    # radial extension of that exact point (see bottom of this function), not as an isotropic
    # inflation of the robot's box — that's what lets it be capped per-direction below.
    x_max = w1 / 2.0
    x_min = -w1 / 2.0
    y_max = h1 / 2.0
    y_min = -h1 / 2.0

    random_rotations = torch.rand(num_poses, device=device) * 2 * math.pi
    thetas = r2 + random_rotations

    c = torch.cos(thetas).unsqueeze(1)
    s = torch.sin(thetas).unsqueeze(1)

    # 1. The 8 candidate boundary normals of the Minkowski sum: 4 from the (fixed-angle)
    # robot box, 4 from the rotated object box.
    n1_x = torch.tensor([[1.0, 0.0, -1.0, 0.0]], device=device).expand(num_poses, -1)
    n1_y = torch.tensor([[0.0, 1.0, 0.0, -1.0]], device=device).expand(num_poses, -1)

    n2_x = torch.cat([c, -s, -c, s], dim=1)
    n2_y = torch.cat([s, c, -s, -c], dim=1)

    nx = torch.cat([n1_x, n2_x], dim=1)
    ny = torch.cat([n1_y, n2_y], dim=1)

    # Support distance from the origin to each boundary line.
    s1 = (torch.relu(nx) * x_max + torch.relu(-nx) * (-x_min) +
          torch.relu(ny) * y_max + torch.relu(-ny) * (-y_min))
    s2 = (w2 * torch.abs(nx * c + ny * s) + h2 * torch.abs(-nx * s + ny * c)) / 2.0
    d = s1 + s2

    # 2. Sort the 8 normals by angle (per-pose, since object rotation shuffles their order
    # relative to the fixed robot normals) to walk the octagon boundary in order.
    normal_angles = torch.atan2(ny, nx)
    order = torch.argsort(normal_angles, dim=1)
    nx = torch.gather(nx, 1, order)
    ny = torch.gather(ny, 1, order)
    d = torch.gather(d, 1, order)

    # 3. Each octagon vertex is the intersection of two consecutive support lines
    # nx*X + ny*Y = d. Solve the 2x2 system per consecutive pair (wrapping around).
    nx_next = torch.roll(nx, -1, dims=1)
    ny_next = torch.roll(ny, -1, dims=1)
    d_next = torch.roll(d, -1, dims=1)

    det = nx * ny_next - ny * nx_next
    det_safe = torch.where(det.abs() > 1e-9, det, torch.full_like(det, 1e-9))
    vx = (d * ny_next - ny * d_next) / det_safe
    vy = (nx * d_next - d * nx_next) / det_safe

    # 4. Cumulative arc length around the boundary (edge i runs from vertex i to i+1),
    # sampled uniformly (no side/cone restriction — the full boundary is eligible).
    vx_next = torch.roll(vx, -1, dims=1)
    vy_next = torch.roll(vy, -1, dims=1)
    edge_len = torch.sqrt((vx_next - vx) ** 2 + (vy_next - vy) ** 2 + 1e-12)
    cum_len = torch.cumsum(edge_len, dim=1)
    perimeter = cum_len[:, -1:]
    seg_start = cum_len - edge_len

    target = torch.rand(num_poses, 1, device=device) * perimeter
    on_edge = (target >= seg_start) & (target < seg_start + edge_len)
    on_edge = on_edge | ((seg_start + edge_len) >= perimeter) & (target >= seg_start)
    first_hit = torch.argmax(on_edge.float(), dim=1, keepdim=True)

    local_pos = target - seg_start.gather(1, first_hit)
    frac = local_pos / edge_len.gather(1, first_hit).clamp(min=1e-9)

    vx0 = vx.gather(1, first_hit)
    vy0 = vy.gather(1, first_hit)
    vx1 = vx_next.gather(1, first_hit)
    vy1 = vy_next.gather(1, first_hit)

    x = (vx0 + frac * (vx1 - vx0)).squeeze(1)
    y = (vy0 + frac * (vy1 - vy0)).squeeze(1)

    # ── Radial gap: extend the exact touching point outward, away from the origin, by up to
    # `gap` metres — capped per-direction by reach_angles/reach_radii if given. ──
    if gap > 0.0:
        touching_dist = torch.sqrt(x * x + y * y).clamp(min=1e-6)
        ray_x = x / touching_dist
        ray_y = y / touching_dist
        if reach_angles is not None:
            theta_place = torch.atan2(y, x).cpu().numpy()
            r_max_np = np.interp(theta_place, reach_angles, reach_radii, period=2 * math.pi)
            r_max = torch.as_tensor(r_max_np, device=device, dtype=x.dtype)
            # reach_radii bounds how far a FOOT (a point) can go, but what actually needs to be
            # within that reach is the object's NEAR surface, not its centre — the "spawn point"
            # x,y is the object's centre, sitting a further s2_ray beyond its own near surface
            # along this exact ray. s2_ray is the object's own support distance (same formula as
            # `s2` above, evaluated along the ray direction instead of an octagon edge normal) —
            # its own rotation (c, s) makes this depend on which of the object's faces/corners
            # ends up pointing back down the ray, not just a fixed half-extent.
            ray_c = c.squeeze(1)
            ray_s = s.squeeze(1)
            s2_ray = (w2 * torch.abs(ray_x * ray_c + ray_y * ray_s)
                      + h2 * torch.abs(-ray_x * ray_s + ray_y * ray_c)) / 2.0
            max_extra = torch.clamp(r_max - touching_dist + s2_ray, min=0.0).clamp(max=gap)
        else:
            max_extra = torch.full_like(touching_dist, gap)
        # Sampled per POSE (not once for the whole call) so envs resetting in the same batch —
        # e.g. every env's very first reset, all in one generate_touching_poses() call — don't
        # all end up sharing the exact same clearance and only vary by which face/rotation
        # they land on.
        extra = torch.rand(num_poses, device=device) * max_extra
        x = x + ray_x * extra
        y = y + ray_y * extra

    z = torch.zeros(num_poses, device=device)

    qw = torch.cos(thetas / 2.0)
    qx = torch.zeros(num_poses, device=device)
    qy = torch.zeros(num_poses, device=device)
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
                            num_bins: int = 72, num_batches: int = 30, per_foot: bool = False):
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
    per_foot=True instead returns bin_max_radius as (num_feet, num_bins), one envelope per foot
    in foot_body_idx order, with bins that foot never reached left at 0 (NOT neighbour-filled:
    a single leg genuinely can't reach the far side of the body).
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
            rel = foot_pos - root_pos.unsqueeze(1)                      # (num_envs, 4, 2)
            points.append(rel.cpu().numpy())

    if per_foot:
        per = np.concatenate(points, axis=0)                            # (N, num_feet, 2)
        bin_edges = np.linspace(-math.pi, math.pi, num_bins + 1)
        out = np.zeros((per.shape[1], num_bins))
        for f in range(per.shape[1]):
            ang = np.arctan2(per[:, f, 1], per[:, f, 0])
            rad = np.linalg.norm(per[:, f], axis=1)
            b = np.clip(np.digitize(ang, bin_edges) - 1, 0, num_bins - 1)
            np.maximum.at(out[f], b, rad)
        return (bin_edges[:-1] + bin_edges[1:]) / 2.0, out

    pts = np.concatenate(points, axis=0).reshape(-1, 2)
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


def save_reach_debug_plot(path: str, raw_env, robot_obb: dict, obj_obb: dict, usd_for_obb: str,
                           reach_angles: np.ndarray, reach_radii: np.ndarray, spawn_gap: float,
                           num_samples: int = 4000):
    """Saves a JPG (robot-root-local XY, metres) showing:
      - the robot's axis-aligned OBB,
      - its empirical kinematic reach envelope (compute_reach_envelope()),
      - the touching boundary (object just touching the robot, gap=0), and
      - a Monte-Carlo scatter of actual sampled object spawn positions, i.e. exactly what
        generate_touching_poses() hands _apply_close_spawn() every reset (gap=spawn_gap,
        reach-capped).

    Pure sanity check, no effect on the run: lets you eyeball whether objects are spawning
    within kinematic reach and with enough clearance for the legs to actually move, without
    having to infer it from contact yield after the fact.
    """
    import matplotlib
    matplotlib.use("Agg")  # headless — safe alongside Isaac Sim's own render context
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    with torch.no_grad():
        touch = generate_touching_poses(raw_env, robot_obb, obj_obb, num_samples, gap=0.0).cpu().numpy()
        spawn = generate_touching_poses(raw_env, robot_obb, obj_obb, num_samples, gap=spawn_gap,
                                         reach_angles=reach_angles, reach_radii=reach_radii).cpu().numpy()

    fig, ax = plt.subplots(figsize=(8, 8))

    w1, h1 = float(robot_obb["width"]), float(robot_obb["height"])
    ax.add_patch(Rectangle((-w1 / 2, -h1 / 2), w1, h1, fill=False, edgecolor="black",
                            linewidth=2, zorder=5, label="robot OBB"))

    env_x = np.append(reach_radii * np.cos(reach_angles), reach_radii[0] * np.cos(reach_angles[0]))
    env_y = np.append(reach_radii * np.sin(reach_angles), reach_radii[0] * np.sin(reach_angles[0]))
    ax.plot(env_x, env_y, color="tab:blue", linewidth=2, zorder=4, label="kinematic reach envelope")

    ax.scatter(touch[:, 0], touch[:, 1], s=3, color="tab:orange", alpha=0.4,
               label="touching boundary (gap=0)")
    ax.scatter(spawn[:, 0], spawn[:, 1], s=3, color="tab:green", alpha=0.4,
               label=f"sampled spawn positions (gap<={spawn_gap:.3f}m, reach-capped)")

    ax.set_aspect("equal")
    ax.set_xlabel("x (m, robot-root-local)")
    ax.set_ylabel("y (m, robot-root-local)")
    ax.set_title(f"Reach envelope & object spawn area\n{os.path.basename(usd_for_obb)}")
    ax.legend(loc="upper right", fontsize=8, markerscale=3)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150, format="jpg")
    plt.close(fig)
    print(f"[INFO] Saved reach-envelope/spawn-area debug plot to {path}")


# ──────────────────────────────────────────────────────────────────────────────
# OBB-based reset (no goal / navigation logic — the object just spawns close to
# the robot, which relies on random joint velocities to make contact)
# ──────────────────────────────────────────────────────────────────────────────

def _object_near_dist(poses: torch.Tensor, obj_obb: dict) -> torch.Tensor:
    """Distance from the robot origin to the NEAR surface of each object pose (x, y, yaw quat),
    along the ray to its centre -- the same s2_ray support-distance math generate_touching_poses()
    uses for its reach cap."""
    x, y = poses[:, 0], poses[:, 1]
    theta = 2.0 * torch.atan2(poses[:, 6], poses[:, 3])
    c, s = torch.cos(theta), torch.sin(theta)
    dist = torch.sqrt(x * x + y * y).clamp(min=1e-6)
    rx, ry = x / dist, y / dist
    s2_ray = (float(obj_obb["width"]) * torch.abs(rx * c + ry * s)
              + float(obj_obb["height"]) * torch.abs(-rx * s + ry * c)) / 2.0
    return dist - s2_ray


def _sample_leg_reachable(raw_env, robot_obb, obj_obb, spawn_gap, reach_angles, leg_reach_radii,
                          legs: torch.Tensor, max_rounds: int = 200):
    """Object poses (len(legs), 7) whose near surface lies within the per-foot reach envelope of
    each entry's moving leg (`leg_reach_radii` [num_legs, num_bins], `legs` leg indices). Poses
    are drawn with that leg's own envelope as the gap cap, then rejection-sampled on bearing
    (a leg can't reach the far side of the body at all)."""
    device = raw_env.device
    poses = torch.zeros(len(legs), 7, device=device)
    todo = torch.arange(len(legs), device=device)
    for _ in range(max_rounds):
        for leg in legs[todo].unique().tolist():
            sub = todo[legs[todo] == leg]
            poses[sub] = generate_touching_poses(raw_env, robot_obb, obj_obb, len(sub), gap=spawn_gap,
                                                 reach_angles=reach_angles, reach_radii=leg_reach_radii[leg])
        p = poses[todo]
        bearing = torch.atan2(p[:, 1], p[:, 0]).cpu().numpy()
        r_leg = np.stack([np.interp(b, reach_angles, leg_reach_radii[l], period=2 * math.pi)
                          for b, l in zip(bearing, legs[todo].tolist())]) if len(todo) else np.zeros(0)
        ok = _object_near_dist(p, obj_obb) <= torch.as_tensor(r_leg, device=device, dtype=p.dtype)
        todo = todo[~ok]
        if todo.numel() == 0:
            return poses
    print(f"[WARNING] {todo.numel()} spawn(s) still outside the moving leg's reach after {max_rounds} "
          f"redraws; using them anyway.")
    return poses


def _apply_close_spawn(raw_env, reset_ids: torch.Tensor, obj_obb: dict, robot_obb: dict, spawn_gap: float,
                        reach_angles: np.ndarray = None, reach_radii: np.ndarray = None, capture=None,
                        leg_reach_radii: np.ndarray = None, moving_leg: torch.Tensor = None,
                        frozen_z: torch.Tensor = None):
    """
    For each env in reset_ids:
      - Robot:  left at its DEFAULT root pose — default position, default (yaw = 0)
                orientation, default joint positions.
      - Object: moved to a fresh touching pose somewhere around the robot at a random yaw,
                at most `spawn_gap` metres beyond touching, further capped per-direction by
                the robot's own kinematic foot-reach envelope if `reach_angles`/`reach_radii`
                are given (see compute_reach_envelope()). With leg_reach_radii/moving_leg
                (--single_leg), only where env's moving leg can reach it.
      frozen_z: optional (len(reset_ids),) root heights, NaN = keep the default; used for the
                frozen-base episodes, whose pinned root sits at --base_height.

    Same convention as play_H1_IKPO.py / play_Jackal.py / play_RF.py: the robot stays put and
    the OBJECT goes around it.  The previous version of this function did the reverse — object
    pinned at the env origin, robot moved to the touch point AND yawed to face it — which put
    the object at bearing 0° in the robot's frame in every single episode: the front legs
    collected ~85% of all contacts and the hind legs ~6%.  Holding the robot at its default yaw
    is also what makes the two frames the rest of the spawn math is written in correct — the
    axis-aligned robot rectangle inside generate_touching_poses() and the root-local reach
    envelope from compute_reach_envelope() are both only valid for an un-yawed robot.
    """
    num = len(reset_ids)
    device = raw_env.device

    # Object pose relative to the robot rectangle sitting axis-aligned at the origin. With
    # --record, spawns that would hide the robot behind the object from the camera are redrawn
    # (robot at the origin of this frame).
    def _sample(idx):
        if moving_leg is not None:
            return _sample_leg_reachable(raw_env, robot_obb, obj_obb, spawn_gap, reach_angles,
                                         leg_reach_radii, moving_leg[reset_ids][idx])
        return generate_touching_poses(raw_env, robot_obb, obj_obb, len(idx), gap=spawn_gap,
                                       reach_angles=reach_angles, reach_radii=reach_radii)
    if capture is not None:
        spawn_poses = capture.sample_visible_spawns(_sample, num, torch.zeros(num, 2, device=device))
    else:
        spawn_poses = _sample(torch.arange(num, device=device))

    # ── Robot state: untouched defaults ──
    robot_state = raw_env.scene["robot"].data.default_root_state[reset_ids].clone()
    if frozen_z is not None:
        robot_state[:, 2] = torch.where(torch.isnan(frozen_z), robot_state[:, 2], frozen_z)
    default_joints = raw_env.scene["robot"].data.default_joint_pos[reset_ids].clone()

    # ── Object state ──
    # spawn_poses x/y are ROBOT-ROOT-LOCAL, so they get offset by wherever the robot's own
    # default root pose sits in the env frame (Anymal C's cfg puts it at y = -0.8, not on the
    # env origin) before being written out as an env-relative pose (is_relative=True below).
    # z_min is the lowest point of the object in USD local frame (metres). Placing the origin
    # at (-z_min + 0.01) ensures the geometry bottom is 1 cm above z=0.
    z_min = obj_obb.get("z_min", 0.0)
    obj_z = max(-z_min + 0.01, 0.01)          # always at least 1 cm above ground

    obj_state = torch.zeros(num, 7, device=device)
    obj_state[:, 0] = robot_state[:, 0] + spawn_poses[:, 0]
    obj_state[:, 1] = robot_state[:, 1] + spawn_poses[:, 1]
    obj_state[:, 2] = obj_z
    obj_state[:, 3:7] = spawn_poses[:, 3:7]              # quat encodes the object's random yaw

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


def _resample_joint_vel_targets(joint_vel_targets: torch.Tensor, vel_limits: torch.Tensor, reset_ids: torch.Tensor):
    """Sample a fresh, independent random target velocity per joint (in-place), clipped to
    that joint's actuator velocity limit (`vel_limits`, shape [num_envs, num_joints])."""
    num = len(reset_ids)
    num_joints = joint_vel_targets.shape[1]
    unit = torch.rand(num, num_joints, device=joint_vel_targets.device) * 2.0 - 1.0  # U[-1, 1)
    joint_vel_targets[reset_ids] = unit * vel_limits[reset_ids]


LEG_PREFIXES = ["LF_", "RF_", "LH_", "RH_"]


def _resample_held_legs(held_joint_mask: torch.Tensor, held_joint_offset: torch.Tensor, leg_joint_mask: torch.Tensor,
                        reset_ids: torch.Tensor, hold_prob: float, noise: float, moving_leg: torch.Tensor = None,
                        single_leg: str = None):
    """Per episode (in-place): with probability `hold_prob` pick 1-3 random legs whose joints are held
    near their spawn angles; otherwise hold none. `leg_joint_mask` is [num_legs, num_joints] bool.

    single_leg (a LEG_PREFIXES name without '_', or 'random'): instead hold every leg but one, and
    write the moving leg's index into `moving_leg[reset_ids]`."""
    num = len(reset_ids)
    device = held_joint_mask.device
    num_legs = leg_joint_mask.shape[0]
    if single_leg is not None:
        if single_leg == "random":
            legs = torch.randint(0, num_legs, (num,), device=device)
        else:
            legs = torch.full((num,), LEG_PREFIXES.index(single_leg + "_"), device=device, dtype=torch.long)
        moving_leg[reset_ids] = legs
        held_joint_mask[reset_ids] = leg_joint_mask.any(dim=0).unsqueeze(0) & ~leg_joint_mask[legs]
        held_joint_offset[reset_ids] = (torch.rand(num, held_joint_offset.shape[1], device=device) * 2.0 - 1.0) * noise
        return
    hold = torch.rand(num, device=device) < hold_prob
    num_held = torch.randint(1, num_legs, (num,), device=device) * hold  # 1..num_legs-1, or 0
    # Random leg permutation per env: the first `num_held` legs of it are held.
    rank = torch.rand(num, num_legs, device=device).argsort(dim=1).argsort(dim=1)
    held_legs = rank < num_held.unsqueeze(1)                               # [num, num_legs]
    held_joint_mask[reset_ids] = (held_legs.unsqueeze(-1) & leg_joint_mask.unsqueeze(0)).any(dim=1)
    held_joint_offset[reset_ids] = (torch.rand(num, held_joint_offset.shape[1], device=device) * 2.0 - 1.0) * noise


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

    # ── No trained policy: drive every leg joint directly with a random target velocity ──
    env_cfg.actions = RandomJointVelActionsCfg()

    # ── Drop the base-touches-ground termination ──
    # terminations.base_contact is mdp.illegal_contact_filtered(sensor_cfg="objsensor_base"),
    # which — despite the name — fires when the base's TOTAL contact force exceeds the force it
    # is exerting on the filtered OBJECT by >10%, i.e. the base is pressing on something that
    # is not the object: in practice the ground, once the robot has toppled onto its belly.
    # That's a sensible failure for the navigating robot this cfg was written for, but here the
    # robot is deliberately flailing its legs at random, so going down is both expected and a
    # perfectly good pose to keep collecting contacts from — the episode should end on a
    # contact or on the no-contact timeout below, not on the base grounding out. Setting the
    # term to None removes it from the TerminationManager entirely (see its _prepare_terms).
    env_cfg.terminations.base_contact = None

    # ── Frozen base: weld the root in place (PhysX fixed root link) at standing height ──
    if args_cli.freeze_base:
        env_cfg.scene.robot.spawn.articulation_props.fix_root_link = True
        x, y, _ = env_cfg.scene.robot.init_state.pos
        env_cfg.scene.robot.init_state.pos = (x, y, args_cli.base_height)
        print(f"[INFO] --freeze_base: root fixed at z={args_cli.base_height} m")

    # Filming needs the envs far enough apart that no neighbouring env's object (or robot)
    # drifts into shot. Spacing only moves the env origins; spawning is robot-local.
    if args_cli.env_spacing is not None:
        env_cfg.scene.env_spacing = args_cli.env_spacing
    elif args_cli.record:
        env_cfg.scene.env_spacing = 30.0
        print(f"[INFO] --record: env_spacing raised to {env_cfg.scene.env_spacing} m so neighbouring "
              f"envs stay out of frame (override with --env_spacing).")

    # The navigation cfg steps at decimation = low-level decimation x 5 (0.1 s per env.step()),
    # i.e. 10 Hz -- too coarse to film at 24 fps (MatteCapture can take at most one frame per
    # step, so the footage would play back 2.4x too fast). Filming drops it to the low-level
    # policy's own rate (sim.render_interval, 0.02 s). The joint targets advance by vel * dt
    # per step, so commanded joint speeds are unchanged; only the target is updated more often.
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

    # ── Contact logger (manual, same as play_RF / play_H1) ──
    # Drives the objsensor_* contact sensors every step, buffers contact logs,
    # and reports which envs registered a contact so we can OBB-respawn them.
    # history_length must be < episode length in steps (4s / 0.1s = 40) so a touch can
    # propagate to t0 before the episode times out. 10 steps = 1.0s history, matching
    # play_H1.py / play_RF.py, and leaves 30 steps of slack for touch timing.
    # step_decimation is expressed as a 0.2 s slot spacing (2 steps at the cfg's 0.1 s step) so
    # the history window stays 1.0 s when --record shortens the env step.
    contact_logger = mdp.ContactLogger(
        raw_env, buffer_size=300, history_length=5, step_decimation=max(1, round(0.2 / dt)),
        gather_mode="random_joint_vel" + ("_frozen_base" if args_cli.freeze_base else "")
                    + ("_single_leg" if args_cli.single_leg else ""),
    )

    # ── Warm-up: one hold-position step (target = current joint pos, i.e. a true no-op
    #    for the position-tracking actuators) to populate body positions ──
    with torch.no_grad():
        env.step(raw_env.scene["robot"].data.joint_pos.clone())
    robot_obb = _compute_robot_obb(raw_env)

    # Per-joint actuator velocity limit (rad/s), shape [num_envs, num_joints], same order
    # as the JointPositionAction's `.*` joint resolution (i.e. raw_env.scene["robot"].data
    # order, since it matches every joint on the articulation).
    vel_limits = raw_env.scene["robot"].data.soft_joint_vel_limits.clone()
    joint_vel_targets = torch.zeros_like(vel_limits)

    # Per-joint position limits [lower, upper] (rad), shape [num_envs, num_joints, 2], from
    # the USD's own joint limits (soft = ~95% of the hard USD range by default, matching how
    # Isaac Lab's own position-tracking policies avoid slamming into the mechanical stops).
    # Physics itself would stop the joint at the hard limit regardless, but without clamping
    # the *target* here it keeps ratcheting past the stop every step, growing an ever-larger
    # position error that's fed into the learned ANYdrive actuator network — pushing it well
    # outside the range it was trained on and producing erratic torque near the limits.
    pos_limits = raw_env.scene["robot"].data.soft_joint_pos_limits.clone()

    # ── Held legs: per episode, 0 or 1-3 legs track their spawn (default) joint angles instead of
    # flailing, so the robot doesn't nearly always end up on its belly. See --hold_legs_prob. ──
    default_joint_pos = raw_env.scene["robot"].data.default_joint_pos.clone()
    joint_names = raw_env.scene["robot"].data.joint_names
    leg_joint_mask = torch.tensor([[n.startswith(pre) for n in joint_names] for pre in LEG_PREFIXES],
                                  device=raw_env.device, dtype=torch.bool)
    assert leg_joint_mask.any(dim=1).all() and leg_joint_mask.sum(dim=0).le(1).all(), \
        f"Could not map joints {joint_names} onto legs {LEG_PREFIXES}"
    held_joint_mask = torch.zeros_like(default_joint_pos, dtype=torch.bool)
    held_joint_offset = torch.zeros_like(default_joint_pos)
    moving_leg = torch.zeros(raw_env.num_envs, device=raw_env.device, dtype=torch.long)

    # ── Frozen-base episodes (--freeze_base_prob): pinned every physics substep by the action
    # term at the default root x/y/yaw and --base_height. With --freeze_base the root is a real
    # PhysX fixed joint instead, so every episode is frozen and nothing needs pinning. ──
    pin_term = raw_env.action_manager.get_term("joint_pos")
    pin_pose = raw_env.scene["robot"].data.default_root_state[:, :7].clone()
    pin_pose[:, :3] += raw_env.scene.env_origins
    pin_pose[:, 2] = raw_env.scene.env_origins[:, 2] + args_cli.base_height
    pin_term.pin_pose = pin_pose
    base_frozen = torch.full((raw_env.num_envs,), bool(args_cli.freeze_base), device=raw_env.device)
    contact_logger.env_tags["base_frozen"] = base_frozen

    def _resample_frozen(ids):
        """Per-episode frozen draw for `ids`; returns their root heights for _apply_close_spawn
        (NaN = free base, keeps the cfg's default drop-in height)."""
        if not args_cli.freeze_base:
            base_frozen[ids] = torch.rand(len(ids), device=raw_env.device) < args_cli.freeze_base_prob
            pin_term.pin_ids = base_frozen.nonzero(as_tuple=True)[0]
        return torch.where(base_frozen[ids], torch.full((len(ids),), args_cli.base_height, device=raw_env.device),
                           torch.full((len(ids),), float("nan"), device=raw_env.device))

    # ── Kinematic reach envelope: bound how far the object may spawn from the robot by the
    # robot's OWN, direction-dependent foot reach, not an isotropic constant -- same role
    # play_H1_IKPO.py's / play_RF.py's reach envelope plays for their spawning. See
    # compute_reach_envelope()'s docstring for why this is an empirical FK sweep rather than an
    # analytic model.
    body_names = raw_env.scene["robot"].data.body_names
    foot_body_idx = torch.tensor([body_names.index(n) for n in FOOT_LINKS], device=raw_env.device, dtype=torch.long)
    print(f"[INFO] Sweeping kinematic reach envelope ({raw_env.num_envs} probes/batch)...")
    reach_angles, reach_radii = compute_reach_envelope(raw_env, pos_limits, foot_body_idx)
    # Per-leg envelopes (FOOT_LINKS order) to keep --single_leg spawns within the moving leg's reach.
    leg_reach_radii = None
    if args_cli.single_leg:
        assert [f.split("_")[0] + "_" for f in FOOT_LINKS] == LEG_PREFIXES
        _, leg_reach_radii = compute_reach_envelope(raw_env, pos_limits, foot_body_idx, per_foot=True)
    print(f"[INFO] Kinematic reach envelope: front={np.interp(0.0, reach_angles, reach_radii):.3f}m, "
          f"back={np.interp(math.pi, reach_angles, reach_radii, period=2 * math.pi):.3f}m, "
          f"left={np.interp(math.pi / 2, reach_angles, reach_radii, period=2 * math.pi):.3f}m, "
          f"right={np.interp(-math.pi / 2, reach_angles, reach_radii, period=2 * math.pi):.3f}m, "
          f"max={reach_radii.max():.3f}m")

    if args_cli.spawn_gap is None:
        spawn_gap = float(reach_radii.max())
    else:
        spawn_gap = min(args_cli.spawn_gap, float(reach_radii.max()))
        if args_cli.spawn_gap > reach_radii.max():
            print(f"[WARNING] --spawn_gap={args_cli.spawn_gap:.3f}m exceeds the robot's farthest kinematic reach "
                  f"in any direction ({reach_radii.max():.3f}m); clamping to it. The per-direction envelope above "
                  f"still applies underneath this, so most directions are capped well below this value anyway.")
    print(f"[INFO] Effective spawn_gap: {spawn_gap:.3f}m (per-direction reach envelope applies on top of this)")

    # ── Debug plot: reach envelope + sampled spawn area, purely informational ──
    if args_cli.debug_plot != "":
        debug_plot_path = args_cli.debug_plot or f"{str(Path(usd_for_obb).with_suffix(''))}_reach_debug.jpg"
        save_reach_debug_plot(debug_plot_path, raw_env, robot_obb, obj_obb, usd_for_obb,
                              reach_angles, reach_radii, spawn_gap)

    # ── Initial OBB spawn + random joint velocities for all envs ──
    all_ids = torch.arange(env.num_envs, device=raw_env.device)
    # ── Transparent-background capture rig (no-op without --record) ───────────
    # Matte ground + per-env cameras parked in each env's OBJECT frame. Apart from redrawing
    # spawns that would hide the robot behind the object, it leaves spawning, joint targets,
    # contact logging and resets alone.
    capture = matte_capture.MatteCapture(raw_env, args_cli, obj_obb, tag="anymal_random_joint_vel")

    # Held legs first: with --single_leg the spawn depends on which leg moves.
    _resample_held_legs(held_joint_mask, held_joint_offset, leg_joint_mask, all_ids,
                        args_cli.hold_legs_prob, args_cli.hold_legs_noise, moving_leg, args_cli.single_leg)
    _apply_close_spawn(raw_env, all_ids, obj_obb, robot_obb, spawn_gap, reach_angles, reach_radii, capture,
                       leg_reach_radii, moving_leg if args_cli.single_leg else None, _resample_frozen(all_ids))
    _resample_joint_vel_targets(joint_vel_targets, vel_limits, all_ids)
    # Persistent position target, advanced by vel*dt every step (see the main loop). Every reset
    # writes default joint positions, so that's where each episode's target starts.
    joint_pos_target = default_joint_pos.clone()

    # Objects are now at their first touching poses: frame them.
    capture.place_cameras()
    # Render settings get partially reset while the renderer initialises, so re-assert them
    # once the first frames have been pumped.
    capture.apply_render_settings()

    # ── Early respawn for envs that never touch anything ──
    # The env cfg's own time_out fires at episode_length_s (4s) regardless of what happened;
    # this cuts an episode short at NO_CONTACT_TIMEOUT_S, but ONLY for envs whose contact
    # history is still entirely NaN (nothing touched yet). An env that HAS touched keeps
    # running to the cfg time_out: the log only fires once the touch has propagated from the
    # newest to the oldest history slot (history_length=5 slots x step_decimation=2 env steps
    # = 1.0s here), so respawning it at 3s would discard a contact that was about to be
    # written. Same fallback role play_H1_IKPO.py's max_ticks plays, just gated on "no contact
    # yet" instead of applying to every episode.
    NO_CONTACT_TIMEOUT_S = 3.0
    no_contact_max_ticks = max(1, int(round(NO_CONTACT_TIMEOUT_S / dt)))
    env_ticker = torch.zeros(env.num_envs, device=raw_env.device, dtype=torch.long)
    print(f"[INFO] Envs with no contact after {NO_CONTACT_TIMEOUT_S}s "
          f"({no_contact_max_ticks} env steps @ {dt:.3f}s) respawn early.")

    total_contacts = 0
    CONTACT_THRESHOLD = args_cli.contacts_to_generate

    # Every env is already mid-episode-1 from the initial spawn above; each subsequent respawn
    # (contact or timeout) below starts a fresh one for that env. Logged to metadata.csv so a
    # run's contact YIELD (contacts / episode) is comparable across runs/robots.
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
                # envs_with_no_contacts_ever[i] == True → no sensor on env i has seen a contact
                # at all this episode (all-NaN contact history); gates the early respawn below.
                envs_to_reset, envs_with_no_contacts_ever, envs_logged = contact_logger.step()

                # Which body parts the logged contacts were made with (only needed to sort the
                # capture into per-part clips). Read NOW, before reset_idx() wipes the history.
                contact_parts = matte_capture.contact_parts_from_logger(capture, contact_logger, envs_logged)

                contacts_this_step = int(envs_to_reset.sum().item())
                if contacts_this_step > 0:
                    total_contacts += contacts_this_step
                    pbar.update(contacts_this_step)

                # ── OBB re-spawn the envs that just made contact (also fold in any
                #    envs the env terminated on its own, e.g. time_out / no_contact) ──
                reset_mask = envs_to_reset.clone()
                no_contact_timeout = (env_ticker >= no_contact_max_ticks) & envs_with_no_contacts_ever
                reset_mask |= no_contact_timeout

                # Each env's per-joint random velocity target is held constant for the whole
                # episode (resampled below only for envs about to respawn). The actuators are
                # position-tracking (see note above `RandomJointVelActionsCfg`), so a constant
                # velocity is commanded by advancing a PERSISTENT position target by vel * step_dt
                # each step, clamped to the soft joint limits. It must accumulate rather than be
                # re-anchored to the current joint pos (--reanchor_targets): re-anchoring caps the
                # tracking error at vel*dt (<=0.75 rad at the 0.1 s step, 0.15 rad under --record),
                # so a leg blocked by the object pushed with only a fraction of the ANYdrive's
                # 80 N*m (measured: median peak contact force 57 N at 0.1 s, 10 N and no object
                # motion under --record). Accumulated, a blocked joint's error keeps growing until
                # the actuator's own effort clip caps the push. Same fix as play_H1_IKPO.py.
                if args_cli.reanchor_targets:
                    joint_pos_target = raw_env.scene["robot"].data.joint_pos + joint_vel_targets * dt
                else:
                    joint_pos_target += joint_vel_targets * dt
                # Held legs instead track a fixed target near their spawn angles.
                joint_pos_target = torch.where(held_joint_mask, default_joint_pos + held_joint_offset, joint_pos_target)
                joint_pos_target.clamp_(min=pos_limits[..., 0], max=pos_limits[..., 1])
                _, _, done, _ = env.step(joint_pos_target)

                reset_mask |= done.bool()
                env_ticker += 1
                if reset_mask.any():
                    ids = reset_mask.nonzero(as_tuple=True)[0]
                    total_episodes += len(ids)
                    # File each ending episode's frames before the respawn: contact clips go to
                    # contacts/<body_part>/, the rest are dropped (or kept with --keep_no_contact).
                    if capture.enabled and capture.sort_by_contact:
                        reasons = {i: ("no_contact_timeout" if bool(no_contact_timeout[i]) else "timeout")
                                   for i in ids.tolist() if i not in contact_parts}
                        capture.end_episodes(ids, contact_parts, reasons)
                    _resample_held_legs(held_joint_mask, held_joint_offset, leg_joint_mask, ids,
                                        args_cli.hold_legs_prob, args_cli.hold_legs_noise, moving_leg,
                                        args_cli.single_leg)
                    _apply_close_spawn(raw_env, ids, obj_obb, robot_obb, spawn_gap, reach_angles, reach_radii,
                                       capture, leg_reach_radii, moving_leg if args_cli.single_leg else None,
                                       _resample_frozen(ids))
                    _resample_joint_vel_targets(joint_vel_targets, vel_limits, ids)
                    joint_pos_target[ids] = default_joint_pos[ids]
                    contact_logger.reset_idx(ids)
                    env_ticker[ids] = 0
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
    if args_cli.record and not args_cli.single_leg:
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
        staged = stage_log_for_background_parse(log_file_path, 0, args_cli.num_envs, num_episodes=total_episodes)
        if args_cli.record:
            # --record --single_leg: the contacts ARE the visualization, so parse them right here
            # into the capture's own folder (next to contacts/<body_part>/ clips), never into the
            # dataset's contact_data_root.
            import subprocess
            pkl_root = os.path.join(capture.out_dir, "contact_pkls")
            parse_env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
            subprocess.run([sys.executable, os.path.join(os.path.dirname(mdp.__file__), "parse_log.py"),
                            "--mode", "background_parse", "--log_file", staged,
                            "--num_envs", str(args_cli.num_envs), "--num_episodes", str(total_episodes),
                            "--contact_data_root", pkl_root], env=parse_env, check=False)
            print(f"[INFO] --record --single_leg: contacts parsed into {pkl_root}", flush=True)
    except Exception as e:
        print(f"[ERROR] Could not locate log file in {log_dir}: {e}")
        raise


if __name__ == "__main__":
    main()
    simulation_app.close()
