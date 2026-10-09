# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
Play H1 with OBB-based spawning, driving the robot with the pre-trained RSL-RL WALKING
policy (the same exported JIT actor scripts/rl_games/play_H1_IKPO.py uses for its WALK
phase) instead of random per-joint velocity targets or cuRobo arm IK. The pelvis is
free-floating, the object spawns a short walk ahead, and a fixed forward velocity command
drives the policy until the robot makes contact (or the episode times out / it falls over),
at which point that env respawns with a fresh object pose.

This is the "locomotion" gather mode: every contact logged here is stamped
gather_mode="locomotion" (see ContactLogger below), which is what pipeline/contact_loop.py's
--locomotion pool counts/limits against in metadata.csv -- kept separate from the
"random_joint_vel", "walk"/"ik" and "policy" pools.

Spawning: the same OBB touching-pose math as scripts/random_joint_vel/play_H1_IKPO.py --
uniform by arc length along the Minkowski-sum boundary, extra clearance capped per-direction
by the robot's own empirical kinematic reach envelope (compute_reach_envelope()) -- with two
differences:
  1. the outer bound is pushed out by --extra_spawn_distance (default 1 m) so the robot has
     room to actually walk before reaching the object, and
  2. the whole placement is rotated about the robot's origin so the object ends up dead ahead
     (+X). This walking policy only ever walks forward, and rotating BOTH the object's position
     and its yaw by the same angle leaves the robot-frame geometry -- which face of the object
     is presented, at what distance -- exactly as sampled, so the contact distribution over the
     object is unchanged; only the bearing the robot approaches from is fixed.
Unlike the random-joint-vel script, the pelvis is NOT pinned (it has to be free to walk), so
there is no per-episode crouch/tilt sampling, no effort-limit scaling and no self-collision
override: the locomotion policy was trained against H1_CFG's nominal actuators.

Usage:
    python ContactSampler/scripts/locomotion/play_H1.py \
        --num_envs=64 --headless \
        --usd_path=/path/to/object.usd \
        --contacts_to_generate=5000
"""

"""Launch Isaac Sim Simulator first."""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(_p for _p in _pl.Path(__file__).resolve().parents if (_p / "project_config.json").exists())))
from synreach_config import cfg
import argparse
import sys
import os
import math
import random
import time
import numpy as np
from scipy.spatial import ConvexHull
from tqdm import tqdm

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

parser = argparse.ArgumentParser(description="Play H1 with OBB-based spawning and a pre-trained walking policy.")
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
                         "touching instead (which leaves the walking policy nothing to walk).")
parser.add_argument("--extra_spawn_distance", type=float, default=1.0,
                    help="Metres added to the whole spawn envelope (both the per-direction kinematic reach cap and "
                         "the global --spawn_gap default), i.e. how much farther out than the random-joint-vel "
                         "script's spawn space the object may land. This is the walking room: at 0 this script "
                         "spawns exactly like scripts/random_joint_vel/play_H1_IKPO.py and the robot is already "
                         "within arm's reach before it takes a step.")
parser.add_argument("--episode_length_s", type=float, default=5.0,
                    help="Per-episode timeout (s). Has to cover the walk-in distance (up to reach + "
                         "--extra_spawn_distance) at --walk_lin_vel_x before a contact can happen at all.")
parser.add_argument(
    "--walk_policy_path",
    type=str,
    default=str(cfg["h1_policy"]),
    help="Path to the exported JIT walking policy (policy.pt) -- same default as "
         "scripts/rl_games/play_H1_IKPO.py's WALK phase.",
)
parser.add_argument("--walk_lin_vel_x", type=float, default=0.6,
                    help="Forward velocity command (m/s) for the walking policy. The object always spawns dead "
                         "ahead (see _apply_spawn), so vy/wz are left at 0 -- the policy was trained with vy=0 "
                         "and only ever needs to walk straight.")
parser.add_argument("--fall_height", type=float, default=0.5,
                    help="Pelvis height (m, above the env origin) below which the robot counts as fallen and its "
                         "env respawns immediately instead of lying there until the episode times out.")
parser.add_argument("--walk_away_dist", type=float, default=0.4,
                    help="Planar clearance (m) from the object's OBB SURFACE beyond which an env whose base is "
                         "also moving AWAY from the object (see --walk_away_steps) respawns early. Inside this "
                         "distance the guard never fires, so a robot brushing past / stumbling into the object -- "
                         "exactly when a contact is about to be logged -- is never cut short. Pass a huge value "
                         "to disable the guard.")
parser.add_argument("--walk_away_steps", type=int, default=5,
                    help="Consecutive env steps the base has to be RECEDING from the object (its OBB-surface "
                         "distance growing faster than --walk_away_speed) before the walked-away guard fires. "
                         ">1 so one gait-cycle wobble, or a shove that pushes the object away, doesn't count.")
parser.add_argument("--walk_away_speed", type=float, default=0.05,
                    help="Minimum rate (m/s) the OBB-surface distance has to grow at for a step to count as "
                         "receding. Filters out the pelvis sway a walking gait produces, which moves the "
                         "distance a few mm either way even while walking straight in.")
parser.add_argument("--env_spacing", type=float, default=None,
                    help="Distance (m) between env origins in the cloned grid. Defaults to the env cfg's "
                         "3.0 m, which is fine for data gathering but puts the neighbouring envs' objects "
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

import torch

import isaaclab.utils.math as math_utils
from isaaclab.envs import ManagerBasedEnv
from isaaclab.utils.buffers import TimestampedBuffer

from source.ContactSampler.ContactSampler.tasks.manager_based.contactsampler import mdp
from source.ContactSampler.ContactSampler.tasks.manager_based.contactsampler.H1_contactsampler_env_cfg import (
    H1_ContactsamplerEnvCfg,
)

# ──────────────────────────────────────────────────────────────────────────────
# OBB helpers (trimmed from play_H1_IKPO.py: no limb/side/front-cone restriction — every
# reset samples uniformly over the whole touching boundary, since all 19 joints move
# randomly and there's no separate walk-forward / arm-reach phase to bias placement for)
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

    reach_angles/reach_radii (both (N,), from compute_reach_envelope()): if given, the extra
    clearance at each sampled point is ADDITIONALLY capped so the object never ends up farther
    from the origin than the robot can actually reach in that specific direction (interpolated
    over these bins) — e.g. much less slack directly behind the pelvis than directly in front,
    since a leg's backward hip-pitch range is far smaller than its forward one. Without these,
    `gap` alone is applied isotropically (equally in every direction).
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
            # reach_radii bounds how far a LIMB TIP (a point) can go, but what actually needs to
            # be within that reach is the object's NEAR surface, not its centre — the "spawn
            # point" x,y is the object's centre, sitting a further s2_ray beyond its own near
            # surface along this exact ray. s2_ray is the object's own support distance (same
            # formula as `s2` above, evaluated along the ray direction instead of an octagon
            # edge normal) — its own rotation (c, s) makes this depend on which of the object's
            # faces/corners ends up pointing back down the ray, not just a fixed half-extent.
            # Leaving this out (i.e. capping the CENTRE at r_max, as an earlier version of this
            # function did) under-uses the real reach budget by exactly this amount and pulls
            # every placement in that much closer than the robot can actually still reach.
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


def get_usd_local_obb(usd_path: str, target_prim: str = None, ignore_prim: list[str] = None,
                       margin: float = 0.01, force_angle: bool = False):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(usd_path, Usd.Stage.LoadAll)
    if not stage:
        print(f"[ERROR] Could not open stage at {usd_path}")
        return None

    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    time_code = Usd.TimeCode.Default()
    all_points = []

    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.PointBased):
            continue
        path_str = str(prim.GetPath())
        if target_prim and target_prim not in path_str:
            continue
        if ignore_prim and any(ignore in path_str for ignore in ignore_prim):
            continue
        mesh = UsdGeom.PointBased(prim)
        points = mesh.GetPointsAttr().Get()
        if not points:
            continue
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
        print(f"[ERROR] No valid mesh points found in {usd_path}")
        return None

    pts = np.vstack(all_points)
    obj_height = float(np.max(pts[:, 2]) - np.min(pts[:, 2]))
    pts_2d = pts[:, :2]

    if force_angle:
        b_min, b_max = np.min(pts_2d, axis=0), np.max(pts_2d, axis=0)
        centroid = (b_min + b_max) / 2.0
        best_obb = {
            "centroid": centroid,
            "angle_offset": 0.0,
            "rotation_matrix": np.eye(2),
            "width": float(b_max[0] - b_min[0]) + 2 * margin,
            "height": float(b_max[1] - b_min[1]) + 2 * margin,
            "object_height": obj_height,
        }
    else:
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
                }

    print(f"[OBB] {os.path.basename(usd_path)}: w={best_obb['width']:.3f}, h={best_obb['height']:.3f}, "
          f"angle={np.degrees(best_obb['angle_offset']):.1f}°")
    return best_obb


def obb_surface_distance(point_xy: torch.Tensor, obj_pos_w: torch.Tensor, obj_quat_w: torch.Tensor,
                         half_extents: torch.Tensor, centroid_local: torch.Tensor,
                         box_angle: float) -> torch.Tensor:
    """Planar distance (m) from each `point_xy` to the SURFACE of the object's OBB (0 when inside).

    Distance to the SURFACE, not to the object root: root-to-root distance would mean the guard
    below fires at a completely different real clearance for a long sofa than for a stool, and
    for the same sofa depending on which way it happens to be turned.

    half_extents / centroid_local / box_angle come from get_usd_local_obb() (width/height are FULL
    extents; centroid and angle_offset are in the object's own USD frame); the object's current
    root pose carries them into the world, so this follows the object if it gets pushed or spun.
    """
    # Object root yaw from its (w, x, y, z) quaternion.
    w, x, y, z = obj_quat_w[:, 0], obj_quat_w[:, 1], obj_quat_w[:, 2], obj_quat_w[:, 3]
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cy, sy = torch.cos(yaw), torch.sin(yaw)

    # Box centre in world = object root + its root rotation applied to the local centroid.
    box_cx = obj_pos_w[:, 0] + cy * centroid_local[0] - sy * centroid_local[1]
    box_cy = obj_pos_w[:, 1] + sy * centroid_local[0] + cy * centroid_local[1]

    # Into the box's own frame -- its axes sit at (root yaw + the OBB's own angle_offset).
    a = yaw + box_angle
    ca, sa = torch.cos(a), torch.sin(a)
    dx = point_xy[:, 0] - box_cx
    dy = point_xy[:, 1] - box_cy
    local_x = ca * dx + sa * dy
    local_y = -sa * dx + ca * dy

    # 2D box SDF, outside part only: anything inside the footprint reads as 0 distance.
    q = torch.stack([local_x.abs() - half_extents[0], local_y.abs() - half_extents[1]], dim=-1)
    return torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1)


def _detaint_asset_buffers(asset):
    """De-taint every lazily-fetched TimestampedBuffer on an asset's data object.

    ArticulationData/RigidObjectData properties (root_link_pose_w, joint_pos, ...) are
    lazily refetched straight from the PhysX GPU Tensor API on first read after each sim
    step. Tensors handed back by that C++ binding come back as PyTorch "inference tensors",
    which is viral: every op consuming one (including the `.clone()` each property getter
    does) produces another inference tensor. The write_*_to_sim() methods do in-place writes
    straight into whatever a getter returns, which crashes ("Inplace update to inference
    tensor...") the first time it's called on a buffer that's never been de-tainted by some
    other incidental read first — which our very first forced reset_to() below would be.
    Reading each property once and replacing its buffer with a fresh, definitely-normal
    tensor breaks the inference lineage once and for all.
    """
    data = asset.data
    for attr_name, buffer in vars(data).items():
        if not isinstance(buffer, TimestampedBuffer):
            continue
        prop_name = attr_name.lstrip("_")
        if not hasattr(type(data), prop_name):
            continue
        tensor = getattr(data, prop_name)  # trigger the lazy (possibly tainted) refetch
        if not isinstance(tensor, torch.Tensor) or not tensor.is_inference():
            continue
        fresh = torch.empty_like(tensor)
        fresh.copy_(tensor)
        buffer.data = fresh


def compute_reach_envelope(env, action_to_artic: torch.Tensor, pos_limits: torch.Tensor,
                            num_bins: int = 72, num_batches: int = 30):
    """Empirical, per-angle max-reach envelope (robot-local X/Y, pelvis-centred), built by
    writing random joint configurations — uniform within each joint's own USD position limits —
    via reset_to() and reading back the resulting limb-tip world positions.

    This is real forward kinematics through the actual kinematic chain and actual joint limits,
    not an analytic model — deliberately, since an analytic one needs to guess which sign of
    each joint moves a limb which way, and that's already been gotten backwards once in this
    script (see the pitch-bias HIP_PITCH_POSITIVE_IS_FORWARD flip). It directly captures e.g.
    "legs can't reach as far behind the pelvis as in front" (hip_pitch's flexion/extension
    range is asymmetric) and "can barely reach to the sides at all" (bounded by hip_yaw's own
    limited range, since the pelvis itself is kinematically pinned, not free to turn).

    Exploits num_envs as a parallel batch of independent probe configurations per reset_to()
    call — cheap, since this is a kinematics-only write (no physics stepping), same mechanism
    reset_to() itself already relies on elsewhere in this script.

    Returns (bin_centers, bin_max_radius): both (num_bins,) numpy arrays spanning [-pi, pi).
    """
    robot = env.scene["robot"]
    aff_object = env.scene["aff_object"]
    device = env.device
    num_envs = env.num_envs

    body_names = robot.data.body_names
    pelvis_idx = body_names.index("pelvis")
    TIP_LINKS = ["left_ankle_link", "right_ankle_link", "left_elbow_link", "right_elbow_link"]
    tip_idx = torch.tensor([body_names.index(n) for n in TIP_LINKS], device=device, dtype=torch.long)
    # The elbow link is the H1's last arm body, but its origin is the elbow JOINT, so on its own it
    # under-reports arm reach by a whole forearm. Shift the two elbow tips to the virtual hand
    # (same fixed offset, in elbow-link frame, as curobo's h1_virtual_hands.urdf).
    VIRTUAL_HAND_OFFSET = torch.tensor([0.2605, 0.0, -0.0185], device=device)
    is_arm_tip = torch.tensor([n.endswith("_elbow_link") for n in TIP_LINKS], device=device)

    # Canonical upright, untilted root pose for the whole sweep: crouch/tilt would just
    # rotate/translate the envelope, so measuring it once here (like robot_obb itself) carries
    # the same simplification already in play for the OBB.
    canonical_root = robot.data.default_root_state[:, 0:7].clone()
    zero_root_vel = torch.zeros((num_envs, 6), device=device)
    default_obj_pose = aff_object.data.default_root_state[:, 0:7].clone()
    zero_obj_vel = torch.zeros((num_envs, 6), device=device)

    lower = pos_limits[..., 0]  # (num_envs, num_joints), action order
    upper = pos_limits[..., 1]
    all_ids = torch.arange(num_envs, device=device)

    points = []
    # torch.no_grad(), NOT inference_mode (which is what the random-joint-vel script uses here):
    # inference_mode would permanently tag the robot/object data buffers this reset_to() writes
    # into as PyTorch "inference tensors", and every later in-place write to them then hard-fails
    # with "Inplace update to inference tensor outside InferenceMode is not allowed". That script
    # gets away with it because its whole main loop also runs inside inference_mode; this one's
    # does not (the walking policy's forward + the per-step reset_to/_apply_spawn writes run under
    # no_grad), so the sweep must not taint them. Same reasoning as the Anymal locomotion script.
    with torch.no_grad():
        for _ in range(num_batches):
            probe_action = lower + torch.rand(num_envs, lower.shape[1], device=device) * (upper - lower)
            probe_artic = torch.zeros_like(probe_action)
            probe_artic[:, action_to_artic] = probe_action

            reset_state = {
                "articulation": {
                    "robot": {
                        "root_pose": canonical_root,
                        "root_velocity": zero_root_vel,
                        "joint_position": probe_artic,
                        "joint_velocity": torch.zeros_like(probe_artic),
                    }
                },
                "rigid_object": {
                    "aff_object": {"root_pose": default_obj_pose, "root_velocity": zero_obj_vel},
                },
                "deformable_object": {},
                "gripper": {},
            }
            env.reset_to(reset_state, env_ids=all_ids, is_relative=True)

            pelvis_pos = robot.data.body_pos_w[:, pelvis_idx, 0:2]     # (num_envs, 2)
            tip_pos = robot.data.body_pos_w[:, tip_idx].clone()        # (num_envs, 4, 3)
            arm_quat = robot.data.body_quat_w[:, tip_idx[is_arm_tip]]  # (num_envs, 2, 4)
            tip_pos[:, is_arm_tip] += math_utils.quat_apply(arm_quat, VIRTUAL_HAND_OFFSET.expand(arm_quat.shape[:-1] + (3,)))
            tip_pos = tip_pos[..., 0:2]                                # (num_envs, 4, 2)
            rel = (tip_pos - pelvis_pos.unsqueeze(1)).reshape(-1, 2)   # (num_envs*4, 2)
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
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    # No gym task id / Hydra config resolution — H1_ContactsamplerEnvCfg is imported and
    # instantiated directly, same as the other H1 play scripts.
    env_cfg = H1_ContactsamplerEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    env_cfg.seed = random.randint(1, 1_000_000)

    # Filming needs the envs far enough apart that no neighbouring env's object (or robot)
    # drifts into shot. Spacing only moves the env origins; spawning is env-local.
    if args_cli.env_spacing is not None:
        env_cfg.scene.env_spacing = args_cli.env_spacing
    elif args_cli.record:
        env_cfg.scene.env_spacing = 30.0
        print(f"[INFO] --record: env_spacing raised to {env_cfg.scene.env_spacing} m so neighbouring "
              f"envs stay out of frame (override with --env_spacing).")

    if args_cli.record and args_cli.usd_path is None:
        args_cli.usd_path = RECORD_DEFAULT_USD
        print(f"[INFO] --record: defaulting --usd_path to {args_cli.usd_path}")

    # The walking policy (RSL-RL H1VelObject) was trained at sim.dt=0.005, decimation=4
    # (50 Hz control). Match that here so the locomotion gait behaves as trained — same
    # override scripts/rl_games/play_H1_IKPO.py makes for its WALK phase.
    env_cfg.sim.dt = 0.005
    env_cfg.decimation = 4
    env_cfg.sim.render_interval = env_cfg.decimation

    # The walking policy needs a free-floating base. The base ContactsamplerSceneCfg fixes the
    # robot's root to the world (fine for stationary IK reaching), so unfix it here.
    env_cfg.scene.robot.spawn.articulation_props.fix_root_link = False

    # NOTE (vs scripts/random_joint_vel/play_H1_IKPO.py): self-collisions stay DISABLED and the
    # actuator effort limits stay at H1_CFG's nominal values. Both of that script's overrides
    # exist because 19 independently-flailing joints need damping; a trained locomotion policy
    # instead needs exactly the actuator authority it was trained with to stay upright.

    if args_cli.usd_path is not None:
        env_cfg.usd_path = args_cli.usd_path
        env_cfg.scene.aff_object.usd_path = args_cli.usd_path
        env_cfg.scene.aff_object.spawn.usd_path = args_cli.usd_path

    usd_for_obb = args_cli.usd_path or env_cfg.usd_path
    obj_obb = get_usd_local_obb(usd_for_obb)
    # H1's own footprint OBB, from a local collected copy of the robot USD (not the Nucleus
    # reference) so this doesn't need network access. Elbow links are excluded: their resting
    # position would otherwise skew the AABB (same reasoning as the other H1 scripts).
    robot_obb = get_usd_local_obb(
        usd_path=str(cfg["robots_root"] / "Collected_h1/h1.usd"),
        ignore_prim=["/h1/left_elbow_link", "/h1/right_elbow_link"],
        force_angle=True,
    )
    if obj_obb is None or robot_obb is None:
        raise RuntimeError("[ERROR] Could not compute OBB from USD (object or robot).")

    env = ManagerBasedEnv(cfg=env_cfg)
    device = env.device
    num_envs = env.num_envs
    dt = env.step_dt

    # The "body_joints" JointPositionAction spans all 19 joints with an EXPLICIT, fixed joint
    # order (preserve_order=True) that does not necessarily match the raw articulation order
    # robot.data.* tensors (and the walking policy's own output) are indexed by. Resolve the
    # mapping once so everything below can be gathered into the right order.
    body_joint_action_term = env.action_manager.get_term("body_joints")
    action_joint_names = body_joint_action_term._joint_names
    robot_joint_names = env.scene["robot"].data.joint_names
    action_to_artic = torch.tensor(
        [robot_joint_names.index(n) for n in action_joint_names], device=device, dtype=torch.long
    )

    # Warm-up: one hold-position step (target = current joint pos in action order, i.e. a true
    # no-op for the position-tracking actuators) so PhysX finishes cooking collision meshes
    # (convex decomposition) before anything else touches the sim.
    with torch.no_grad():
        env.step(env.scene["robot"].data.joint_pos[:, action_to_artic].clone())

    with torch.no_grad():
        _detaint_asset_buffers(env.scene["robot"])
        _detaint_asset_buffers(env.scene["aff_object"])

    # Per-joint position limits (rad), gathered into action order — only needed to drive the
    # reach-envelope FK sweep below (the walking policy handles the joints itself from here on).
    pos_limits = env.scene["robot"].data.soft_joint_pos_limits[:, action_to_artic, :].clone()

    # ── Kinematic reach envelope: the random-joint-vel script's spawn ceiling. Here it is only
    # the BASE of the ceiling — --extra_spawn_distance is added on top (see below) so the robot
    # spawns with walking room instead of already-in-reach.
    print(f"[INFO] Sweeping kinematic reach envelope ({num_envs} probes/batch)...")
    reach_angles, reach_radii = compute_reach_envelope(env, action_to_artic, pos_limits)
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

    # ── Pre-trained walking policy (RSL-RL exported JIT actor) ──
    print(f"[INFO] Loading walking policy from: {args_cli.walk_policy_path}")
    walk_policy = torch.jit.load(args_cli.walk_policy_path, map_location=device)
    walk_policy.eval()

    # The policy's own action term was JointPositionAction over ALL 19 joints, regex-resolved
    # (`joint_names=[".*"]`, preserve_order=False) in the H1VelObject training env, i.e.
    # articulation order. Map by NAME onto this env's explicit "body_joints" order so the
    # 19-dim output lands on the correct action indices regardless of ordering.
    walk_action_indices = [action_joint_names.index(name) for name in robot_joint_names]

    # Used to convert the policy's action offsets (scale=0.5, use_default_offset=True during
    # training) into this env's use_default_offset=False raw joint targets, and by the
    # joint_pos_rel/joint_vel_rel observation terms. Already in articulation order.
    default_joint_pos_articulation_order = env.scene["robot"].data.default_joint_pos.clone()

    walk_last_actions = torch.zeros((num_envs, len(robot_joint_names)), device=device)
    actions = torch.zeros((num_envs, env.action_manager.total_action_dim), device=device)

    # Fixed forward-walking velocity command (vx, vy, wz). The policy was trained with vy=0
    # always and the object always spawns dead ahead (see _apply_spawn), so wz stays 0 too.
    walk_vel_cmd = torch.zeros((num_envs, 3), device=device)
    walk_vel_cmd[:, 0] = args_cli.walk_lin_vel_x

    def compute_walk_obs():
        """Builds the 69-dim policy observation: base_lin_vel, base_ang_vel, projected_gravity,
        velocity_commands, joint_pos_rel, joint_vel_rel, last_action — matching the exact term
        order (and isaaclab.envs.mdp.observations implementations) the H1VelObject locomotion
        policy was trained with."""
        robot = env.scene["robot"]
        joint_pos_rel = robot.data.joint_pos - robot.data.default_joint_pos
        joint_vel_rel = robot.data.joint_vel - robot.data.default_joint_vel
        return torch.cat(
            [
                robot.data.root_lin_vel_b,
                robot.data.root_ang_vel_b,
                robot.data.projected_gravity_b,
                walk_vel_cmd,
                joint_pos_rel,
                joint_vel_rel,
                walk_last_actions,
            ],
            dim=-1,
        )

    # ── Contact logger ──
    # Same window as the random-joint-vel run this mode is meant to be compared against:
    # step_decimation=10 at this env's 0.02 s step_dt = 0.2 s spacing, history_length=5 = 1.0 s.
    # gather_mode="locomotion" is stamped into every logged touch and, via parse_log.py, into
    # metadata.csv's gather_mode column.
    logger = mdp.ContactLogger(
        env, buffer_size=300, history_length=5, step_decimation=10, gather_mode="locomotion"
    )

    def _apply_spawn(reset_ids: torch.Tensor):
        """Robot back to its default standing pose at the env origin; the OBJECT moved to a
        fresh touching pose (plus walking room) DEAD AHEAD of it.

        generate_touching_poses() samples the object's pose around a robot sitting at the origin
        facing +X, so the object can land at any bearing. This policy only walks forward, so the
        whole placement is rotated about the robot's origin by -bearing: the object's position
        goes to (r, 0) and its yaw drops by the same angle. That is a rigid rotation of the
        robot-frame scene, so which face of the object is presented to the robot -- and at what
        distance -- is exactly what was sampled; only the approach bearing is normalised."""
        num = len(reset_ids)
        default_root = env.scene["robot"].data.default_root_state[reset_ids].clone()
        default_joints = env.scene["robot"].data.default_joint_pos[reset_ids].clone()

        def _sample(idx):
            obj_poses = generate_touching_poses(
                env, robot_obb, obj_obb, len(idx), gap=spawn_gap,
                reach_angles=reach_angles, reach_radii=spawn_reach_radii,
            ).to(device)

            x, y = obj_poses[:, 0], obj_poses[:, 1]
            bearing = torch.atan2(y, x)
            radius = torch.sqrt(x * x + y * y)
            # Object yaw as sampled: quat is a pure yaw (qw=cos(t/2), qz=sin(t/2)).
            obj_yaw = 2.0 * torch.atan2(obj_poses[:, 6], obj_poses[:, 3])
            new_yaw = obj_yaw - bearing
            obj_poses[:, 0] = radius
            obj_poses[:, 1] = 0.0
            obj_poses[:, 3] = torch.cos(new_yaw / 2.0)
            obj_poses[:, 4] = 0.0
            obj_poses[:, 5] = 0.0
            obj_poses[:, 6] = torch.sin(new_yaw / 2.0)
            return obj_poses

        # With --record, spawns that would hide the robot behind the object from the camera are
        # redrawn (a plain single draw otherwise). The object's yaw -- and with it the camera's
        # azimuth -- varies per draw even though its position is always dead ahead.
        obj_poses = capture.sample_visible_spawns(_sample, num, default_root[:, :2])

        reset_state = {
            "articulation": {
                "robot": {
                    "root_pose":      default_root[:, 0:7],
                    "root_velocity":  torch.zeros((num, 6), device=device),
                    "joint_position": default_joints,
                    "joint_velocity": torch.zeros_like(default_joints),
                }
            },
            "rigid_object": {
                "aff_object": {
                    "root_pose":     obj_poses,
                    "root_velocity": torch.zeros((num, 6), device=device),
                }
            },
            "deformable_object": {},
            "gripper": {},
        }
        env.reset_to(reset_state, env_ids=reset_ids, is_relative=True)

    # ── Transparent-background capture rig (no-op without --record) ───────────
    # Matte ground + per-env cameras parked in each env's OBJECT frame. Apart from redrawing
    # spawns that would hide the robot behind the object, it leaves spawning, the walking
    # policy, contact logging and resets alone.
    capture = matte_capture.MatteCapture(env, args_cli, obj_obb, tag="h1_locomotion")

    all_ids = torch.arange(num_envs, device=device)
    with torch.no_grad():
        _apply_spawn(all_ids)
    logger.reset_idx(all_ids)

    # Objects are now at their first touching poses: frame them.
    capture.place_cameras()
    # Render settings get partially reset while the renderer initialises, so re-assert them
    # once the first frames have been pumped.
    capture.apply_render_settings()

    # Every env is already mid-episode-1 from the spawn above; each subsequent respawn (contact,
    # timeout, or fall) below starts a fresh one for that env. Logged to metadata.csv so a run's
    # contact YIELD (contacts / episode) is comparable across runs/robots/modes.
    total_episodes = num_envs

    # Fixed per-episode timeout (steps). ManagerBasedEnv has no termination_manager/auto-reset
    # (that's an RL-env-only concept) — env.step() never reports "done" — so without a fallback
    # here an env that walks past the object would keep walking forever. Randomised start so
    # envs don't all time out in lockstep (which would pile every reset onto the same steps).
    max_ticks = max(1, int(args_cli.episode_length_s / dt))
    env_ticker = torch.randint(0, max_ticks, (num_envs,), device=device, dtype=torch.long)

    # ── Walked-away guard ────────────────────────────────────────────────────
    # The object spawns dead ahead and the policy is commanded straight forward, but the gait
    # still drifts: an env that veers off, or that walks straight PAST the object, spends the
    # rest of --episode_length_s walking into empty space with no chance of a contact. Respawn
    # it as soon as it is both (a) clear of the object and (b) demonstrably receding, on the
    # object's OBB SURFACE distance rather than root-to-root (see obb_surface_distance).
    #
    # Receding is measured as the per-step GROWTH of that distance, not as the sign of the
    # pelvis's radial velocity: the pelvis of a walking H1 sways and its instantaneous velocity
    # flips sign within a gait cycle, while the distance itself only grows persistently when the
    # robot is genuinely leaving. Both conditions have to hold on the SAME step, and
    # --walk_away_steps of them in a row, before the episode is cut.
    obj_half_extents = torch.tensor(
        [obj_obb["width"] / 2.0, obj_obb["height"] / 2.0], device=device, dtype=torch.float32
    )
    obj_centroid_local = torch.as_tensor(
        np.asarray(obj_obb["centroid"], dtype=np.float32), device=device
    )
    obj_box_angle = float(obj_obb["angle_offset"])
    # Per-step distance growth that counts as receding, from the per-second rate.
    recede_growth_per_step = args_cli.walk_away_speed * dt

    def _object_surface_dist() -> torch.Tensor:
        """(num_envs,) planar pelvis-to-object-OBB-surface distance, at the current sim state."""
        return obb_surface_distance(
            env.scene["robot"].data.root_pos_w[:, :2],
            env.scene["aff_object"].data.root_pos_w,
            env.scene["aff_object"].data.root_quat_w,
            obj_half_extents, obj_centroid_local, obj_box_angle,
        )

    prev_obj_dist = _object_surface_dist()
    receding_ticker = torch.zeros(num_envs, dtype=torch.long, device=device)
    walked_away_resets = 0

    total_contacts = 0
    CONTACT_THRESHOLD = args_cli.contacts_to_generate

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

            with torch.no_grad():
                # ── Evaluate contacts for THIS step ──
                # (this script never sets spawn_guard_steps, so envs_to_reset == the logger's new
                # envs_logged return here -- counting stays as it was, see ContactLogger.step())
                envs_to_reset, envs_with_no_contacts_ever, envs_logged = logger.step()

                # Which body parts the logged contacts were made with (only needed to sort the
                # capture into per-part clips). Read NOW, before reset_idx() wipes the history.
                contact_parts = matte_capture.contact_parts_from_logger(capture, logger, envs_logged)

                contacts_this_step = int(envs_to_reset.sum().item())
                if contacts_this_step > 0:
                    total_contacts += contacts_this_step
                    pbar.update(contacts_this_step)

                reset_mask = envs_to_reset.clone()
                timed_out = env_ticker > max_ticks
                reset_mask |= timed_out

                # ── Walking policy inference (every step) ──
                walk_obs = compute_walk_obs()
                raw_actions = walk_policy(walk_obs)          # (N, 19), articulation joint order
                walk_last_actions[:] = raw_actions
                # Policy output is an offset from the default pose (scale=0.5); this env's
                # "body_joints" term is use_default_offset=False, i.e. raw joint targets.
                actions[:, walk_action_indices] = default_joint_pos_articulation_order + 0.5 * raw_actions

                env.step(actions)

                # A fallen robot can't reach anything and won't get up — respawn it immediately
                # rather than letting it lie there for the rest of the episode timeout.
                pelvis_height = env.scene["robot"].data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
                fell = pelvis_height < args_cli.fall_height
                reset_mask |= fell

                # Base moving away from the object (see the walked-away guard notes above).
                # Gated on envs_with_no_contacts_ever so an env mid-contact-window -- whose touch
                # is still working its way through the logger's history before it gets written --
                # is left to be reset by the logger itself, with its contact logged.
                obj_dist = _object_surface_dist()
                receding = (obj_dist - prev_obj_dist) > recede_growth_per_step
                receding_ticker = torch.where(
                    receding, receding_ticker + 1, torch.zeros_like(receding_ticker)
                )
                prev_obj_dist = obj_dist
                walked_away = (
                    (receding_ticker >= args_cli.walk_away_steps)
                    & (obj_dist > args_cli.walk_away_dist)
                    & envs_with_no_contacts_ever
                )
                walked_away_resets += int(walked_away.sum().item())
                reset_mask |= walked_away

                env_ticker += 1

                if reset_mask.any():
                    ids = reset_mask.nonzero(as_tuple=True)[0]
                    total_episodes += len(ids)
                    # File each ending episode's frames before the respawn: contact clips go to
                    # contacts/<body_part>/, the rest are dropped (or kept with --keep_no_contact).
                    if capture.enabled and capture.sort_by_contact:
                        reasons = {i: ("fell" if bool(fell[i]) else "walked_away" if bool(walked_away[i])
                                       else "timeout" if bool(timed_out[i]) else "other")
                                   for i in ids.tolist() if i not in contact_parts}
                        capture.end_episodes(ids, contact_parts, reasons)
                    _apply_spawn(ids)
                    logger.reset_idx(ids)
                    env_ticker[ids] = 0
                    walk_last_actions[ids] = 0.0
                    actions[ids] = 0.0
                    # Re-baseline the walked-away guard on the freshly spawned geometry, or the
                    # teleport itself would read as one huge "receding" step next iteration.
                    receding_ticker[ids] = 0
                    prev_obj_dist[ids] = _object_surface_dist()[ids]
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
    print(f"[INFO] Ran {total_episodes} episodes total "
          f"({walked_away_resets} of them cut short by the walked-away guard).")

    logger.flush()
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
        log_file_path = mdp.resolve_kit_log_file(log_dir)
        print(f"[INFO] Using log file: {log_file_path}")
        # Hand off to a background subprocess (see pipeline/contact_loop.py) instead of parsing
        # here, so the next simulation run can start without waiting on this log's parse.
        mdp.stage_log_for_background_parse(log_file_path, 0, args_cli.num_envs, num_episodes=total_episodes)
    except Exception as e:
        print(f"[ERROR] Could not locate log file in {log_dir}: {e}")
        raise


if __name__ == "__main__":
    main()
    simulation_app.close()
