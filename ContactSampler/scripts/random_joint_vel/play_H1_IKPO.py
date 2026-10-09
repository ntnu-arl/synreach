# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Play H1 with OBB-based spawning very close to the object, driving every body joint (19
total: legs, torso, arms — see ActionsCfg.body_joints in H1_contactsampler_env_cfg.py) with
an independent random target velocity (clipped to that joint's actuator velocity limit)
instead of the walking-policy + cuRobo-IK two-phase pipeline in the original
play_H1_IKPO.py.

H1_ContactsamplerEnvCfg spawns the robot with a fixed pelvis by default; this script unfixes
it (fix_root_link=False) and instead pins it kinematically every step to a pose sampled fresh
each episode — a random crouch height and forward tilt — so it's the OBJECT that gets moved to
a touching pose around the (pinned) robot every reset, not the other way round, same as
Anymal's script does in reverse. No walking, no IK, no phase switching, no per-limb reach
tracking: the robot just flails all 19 joints near the object until it makes contact (or the
episode times out), then respawns with a fresh random object pose, crouch/tilt, and joint
velocities.

No gym task id / Hydra config resolution involved: H1_ContactsamplerEnvCfg is imported and
instantiated directly, same as the original play_H1_IKPO.py already did.

Usage:
    python ContactSampler/scripts/random_joint_vel/play_H1_IKPO.py \
        --num_envs=64 --headless \
        --object=Rave \
        --contacts_to_generate=5000

    --object takes a name from objects/obj_lookup_table.jsonl; --usd_path=/path/to/object.usd
    points at a file directly instead.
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

parser = argparse.ArgumentParser(description="Play H1 with OBB-based spawning and random joint velocities.")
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
                         "-dependent (e.g. much less clearance is allowed directly behind the pelvis than directly "
                         "in front, and very little to the sides at all) rather than a single isotropic distance, "
                         "so the object never spawns farther than that specific direction's limbs could plausibly "
                         "swing to reach it. Pass 0 to always spawn exactly touching instead.")
parser.add_argument("--spawn_area_jpg", type=str,
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "spawn_area_debug.jpg"),
                    help="Path to save a top-down JPG visualizing the robot OBB and the object spawn area "
                         "(sampled from the same generate_touching_poses() used at reset time). Pass an empty "
                         "string to skip.")
parser.add_argument("--effort_scale", type=float, default=0.3,
                    help="Multiplier on every actuator's effort_limit_sim (max torque/force it can exert), applied "
                         "on top of H1_CFG's own limits (legs/arms 300 N*m, feet 100 N*m). Random per-joint "
                         "velocity targets have no coordinated policy softening contact -- unscaled, a full-speed "
                         "swing can fling a struck object many metres. 1.0 = H1_CFG's full unmodified strength.")
parser.add_argument("--max_joint_vel", type=float, default=7.5,
                    help="Cap (rad/s) on every joint's random velocity target. H1's USD authors no max joint "
                         "velocity, so the actuator limit falls back to PhysX's default (~5.9e36 rad/s) and "
                         "uncapped targets slam every joint into its position limit at full torque. 7.5 = Anymal's "
                         "ANYdrive velocity_limit (the value play_Anymal.py samples within).")
parser.add_argument("--no_leg_vel_prob", type=float, default=0.05,
                    help="Per-episode chance that every leg joint (hip/knee/ankle) gets a zero velocity "
                         "target, so the legs hold their spawn pose and only the torso/arms move.")
parser.add_argument("--crouch_depth", type=float, default=0.4,
                    help="Max pelvis height drop (m) below the 1.05m standing spawn height. Each reset samples a "
                         "fresh crouch depth uniformly in [0, crouch_depth] (0 = standing, crouch_depth = deepest "
                         "crouch) to simulate reaching down toward the object.")
parser.add_argument("--crouch_front_margin", type=float, default=0.05,
                    help="Extra forward clearance (m) added to the robot OBB's front edge (already stretched to "
                         "cover the crouched knees/toes) when placing the object, scaled linearly with crouch "
                         "depth: 0 when standing, this full amount at --crouch_depth.")
parser.add_argument("--pelvis_tilt_deg", type=float, default=30.0,
                    help="Max forward pelvis pitch tilt (deg) at spawn. Each reset samples a fresh tilt uniformly "
                         "in [0, pelvis_tilt_deg] (0 = upright).")
parser.add_argument("--stall_move_threshold_cm", type=float, default=2.0,
                    help="An end effector (ankle/elbow) counts as having \"moved\" once it's this many cm from "
                         "where it was the last time ANY end effector moved this much. Net displacement, not "
                         "instantaneous speed -- a joint vibrating back and forth has nonzero velocity every step "
                         "but never actually goes anywhere, so a velocity threshold alone can't detect it.")
parser.add_argument("--stall_grace_s", type=float, default=0.1,
                    help="Once every one of the 4 end effectors has stayed within --stall_move_threshold_cm of "
                         "its last significant-movement position for this many consecutive seconds, with no "
                         "contact registered at all this episode, the episode is cut short and respawned instead "
                         "of waiting out the full per-episode timeout.")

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
                             reach_angles: np.ndarray = None, reach_radii: np.ndarray = None,
                             robot_front_x: torch.Tensor = None):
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

    robot_front_x ((num_poses,), optional): per-pose robot-local X the robot's box must extend
    forward to at least — e.g. a crouched H1's toes, which the standing-pose OBB doesn't cover.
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
    if robot_front_x is not None:
        x_max = robot_front_x.clamp(min=x_max).unsqueeze(1)          # (num_poses, 1)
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
    with torch.inference_mode():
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


def _rotated_rect_corners(cx: float, cy: float, w: float, h: float, yaw: float) -> np.ndarray:
    """4 corners (CCW) of a w x h rectangle centred at (cx, cy), rotated by yaw radians."""
    hw, hh = w / 2.0, h / 2.0
    local = np.array([[hw, hh], [-hw, hh], [-hw, -hh], [hw, -hh]])
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    return local @ R.T + np.array([cx, cy])


def save_spawn_area_jpg(env, robot_obb: dict, obj_obb: dict, spawn_gap: float,
                         reach_angles: np.ndarray, reach_radii: np.ndarray,
                         save_path: str, n_samples: int = 4000):
    """Top-down (robot-local X/Y) visualization of the robot's OBB, its empirical per-direction
    kinematic reach envelope, and the region the object's centre can spawn in — the spawn-area
    scatter is built by literally sampling generate_touching_poses() the same way the play loop
    does at reset time, not an analytic approximation of the boundary shape."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    samples = generate_touching_poses(
        env, robot_obb, obj_obb, n_samples, gap=spawn_gap, reach_angles=reach_angles, reach_radii=reach_radii
    ).cpu().numpy()
    xs, ys, qws, qzs = samples[:, 0], samples[:, 1], samples[:, 3], samples[:, 6]

    w1, h1 = float(robot_obb["width"]), float(robot_obb["height"])
    w2, h2 = float(obj_obb["width"]), float(obj_obb["height"])

    fig, ax = plt.subplots(figsize=(8, 8))

    # Empirical kinematic reach envelope (from compute_reach_envelope): the outer limit of
    # where ANY limb tip can physically go, as a function of direction from the pelvis.
    reach_x = reach_radii * np.cos(reach_angles)
    reach_y = reach_radii * np.sin(reach_angles)
    ax.plot(np.append(reach_x, reach_x[0]), np.append(reach_y, reach_y[0]),
            color="tab:red", linewidth=1.5, linestyle="--", alpha=0.7, label="kinematic reach envelope")

    # A handful of actual sampled object footprints (rotated rectangles), for scale/orientation
    # reference, drawn under the scatter so the scatter stays legible on top.
    n_outline = min(12, n_samples)
    for i in np.linspace(0, n_samples - 1, n_outline, dtype=int):
        yaw = 2.0 * math.atan2(qzs[i], qws[i])
        corners = _rotated_rect_corners(xs[i], ys[i], w2, h2, yaw)
        ax.add_patch(mpatches.Polygon(corners, closed=True, facecolor="none",
                                       edgecolor="tab:green", alpha=0.4, linewidth=1))

    ax.scatter(xs, ys, s=2, alpha=0.25, color="tab:orange", label=f"object spawn centre ({n_samples} samples)")

    robot_rect = mpatches.Rectangle((-w1 / 2, -h1 / 2), w1, h1, linewidth=2, edgecolor="tab:blue",
                                     facecolor="tab:blue", alpha=0.15, label="robot OBB")
    ax.add_patch(robot_rect)

    ax.annotate("", xy=(w1 / 2 + 0.2, 0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color="tab:blue", lw=2))
    ax.text(w1 / 2 + 0.25, 0, "front (+X)", color="tab:blue", va="center")

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("robot-local X (m, forward)")
    ax.set_ylabel("robot-local Y (m, left)")
    ax.set_title(
        f"Object spawn area — robot {w1:.2f}x{h1:.2f}m, object {w2:.2f}x{h2:.2f}m\n"
        f"spawn_gap={spawn_gap:.3f}m, reach envelope front={np.interp(0.0, reach_angles, reach_radii):.2f}m "
        f"back={np.interp(math.pi, reach_angles, reach_radii, period=2*math.pi):.2f}m"
    )
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Saved object spawn-area visualization to {save_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Flat-foot leg IK for crouched/tilted spawns
# ──────────────────────────────────────────────────────────────────────────────

# H1 sagittal leg geometry, from Collected_h1/h1.urdf. hip_yaw/hip_roll stay at 0, so hip_pitch,
# knee and ankle all rotate about the pelvis's own Y axis, which is also the axis the spawn tilt
# is applied about -- the whole leg is a planar 3R chain in the pelvis's X/Z plane.
H1_HIP_PITCH_X = 0.039468        # hip_pitch joint, pelvis frame (hip_yaw + hip_roll offsets)
H1_HIP_PITCH_Z = -0.1742
H1_LEG_LINK_LEN = 0.4            # hip_pitch->knee == knee->ankle
H1_SOLE_BELOW_ANKLE = 0.070      # ankle_link collision mesh bottom, ankle-joint frame (h1.usd)
H1_TOE_AHEAD_OF_ANKLE = 0.175    # ankle_link collision mesh front, ankle-joint frame (h1.usd)
H1_KNEE_RADIUS = 0.07            # thigh/shank collision meshes' reach past the knee joint (h1.usd)
H1_FOOT_CLEARANCE = 0.005        # sole height above the ground at spawn
# Root-relative world X of the ankle joint in the default standing pose (hip_pitch -0.28, knee
# 0.79, ankle -0.52 at 1.05 m): where the feet go by default, so a shallow crouch just bends the
# knees in place rather than shuffling the feet.
H1_STAND_ANKLE_X = (H1_HIP_PITCH_X + H1_LEG_LINK_LEN * math.sin(0.28)
                    - H1_LEG_LINK_LEN * math.sin(0.79 - 0.28))


def solve_flat_foot_legs(root_z: torch.Tensor, pitch: torch.Tensor, hip_lim: torch.Tensor,
                         knee_lim: torch.Tensor, ankle_lim: torch.Tensor, max_raise: float,
                         raise_step: float = 0.01, num_foot_x: int = 81):
    """Leg joint angles that put both soles flat on the ground under a pinned, pitched pelvis.

    Lowering/tilting the pelvis with the standing joint angles buries the feet in the ground
    plane; PhysX's depenetration then kicks the whole (pinned) robot into the object. Instead,
    for each env this searches ankle placements along X (relative to the hip) and solves the
    2-link hip->ankle IK in closed form, with the ankle cancelling the chain's accumulated pitch
    so the sole is level. The placement nearest the standing foot position whose joints all sit
    within limits wins. A deep crouch can be infeasible with the feet on the ground (knee can't
    fold far enough, or the ankle can't flatten the foot) -- then the pelvis is raised in
    `raise_step` increments (up to `max_raise`) until it is feasible.

    Args: root_z/pitch (N,) env-local pelvis height and forward pitch (rad, about +Y); *_lim (2,)
    [lower, upper] joint limits (rad).
    Returns: (hip_pitch, knee, ankle, raise, leg_front_x), each (N,); leg_front_x is the
    root-relative X of the legs' frontmost point (toes, or knees when they jut out further). Joint angles are clamped to limits, so an env with no feasible
    solution even at max_raise ends up with a slightly tilted foot.
    """
    device = root_z.device
    n = root_z.shape[0]
    two_l = 2.0 * H1_LEG_LINK_LEN
    lims = torch.stack((hip_lim, knee_lim, ankle_lim))                         # (3, 2)
    ankle_z =H1_SOLE_BELOW_ANKLE + H1_FOOT_CLEARANCE
    cos_p, sin_p = torch.cos(pitch), torch.sin(pitch)
    # Hip_pitch joint in the env-local world frame, root-relative X (Ry(pitch) applied).
    hip_x = H1_HIP_PITCH_X * cos_p + H1_HIP_PITCH_Z * sin_p                    # (N,)
    hip_z_rel = -H1_HIP_PITCH_X * sin_p + H1_HIP_PITCH_Z * cos_p               # (N,)
    foot_dx = torch.linspace(-0.35, 0.45, num_foot_x, device=device)           # (X,) ankle x - hip x
    dx_pref = (H1_STAND_ANKLE_X - hip_x).unsqueeze(1)                          # (N, 1)

    best = torch.zeros((n, 3), device=device)
    best_dx = torch.zeros(n, device=device)
    best_viol = torch.full((n,), float("inf"), device=device)
    raise_amt = torch.zeros(n, device=device)
    unsolved = torch.ones(n, dtype=torch.bool, device=device)
    num_raises = int(round(max_raise / raise_step)) + 1
    for i in range(num_raises):
        r = i * raise_step
        dz = (root_z + r + hip_z_rel - ankle_z).unsqueeze(1).clamp(min=1e-3)   # (N, 1) hip above ankle
        dx = foot_dx.unsqueeze(0).expand(n, -1)                                # (N, X)
        dist = torch.sqrt(dx ** 2 + dz ** 2)
        # Beyond full leg length the foot just hangs straight, hovering above the ground --
        # never penetrating it, so that isn't counted as a violation.
        half_knee = torch.acos((dist / two_l).clamp(max=1.0))
        # gamma: hip->ankle direction as a link angle (0 = straight down, + = ankle behind hip).
        gamma = torch.atan2(-dx, dz)
        thigh = gamma - half_knee                                              # absolute link angles
        shank = gamma + half_knee
        q = torch.stack((thigh - pitch.unsqueeze(1), 2.0 * half_knee, -shank), dim=-1)  # (N, X, 3)
        viol = (torch.relu(lims[:, 0] - q) + torch.relu(q - lims[:, 1])).sum(dim=-1)   # (N, X)
        cost = viol * 1e3 + (dx - dx_pref).abs()
        idx = cost.argmin(dim=1)
        cand_viol = viol.gather(1, idx.unsqueeze(1)).squeeze(1)
        cand_q = q[torch.arange(n, device=device), idx]
        cand_dx = foot_dx[idx]
        # Keep the first (lowest-raise) feasible solution; for never-feasible envs keep the
        # least-violating one seen.
        take = unsolved & (cand_viol < best_viol - 1e-6)
        best[take] = cand_q[take]
        best_dx[take] = cand_dx[take]
        best_viol[take] = cand_viol[take]
        raise_amt[take] = r
        unsolved &= cand_viol > 1e-6
        if not unsolved.any():
            break

    best = torch.clamp(best, min=lims[:, 0], max=lims[:, 1])
    toe_x = hip_x + best_dx + H1_TOE_AHEAD_OF_ANKLE
    knee_x = hip_x - H1_LEG_LINK_LEN * torch.sin(pitch + best[:, 0]) + H1_KNEE_RADIUS
    return best[:, 0], best[:, 1], best[:, 2], raise_amt, torch.max(toe_x, knee_x)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    # No gym task id / Hydra config resolution — the env cfg is imported and instantiated
    # directly (same as the original play_H1_IKPO.py already did).
    env_cfg = H1_ContactsamplerEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    env_cfg.seed = random.randint(1, 1_000_000)

    # Filming needs the envs far enough apart that no neighbouring env's object (or robot)
    # drifts into shot; 3 m is well inside a 4 m camera pull-back. Spacing only moves the env
    # origins, so the spawning maths below -- all of it robot-local -- is untouched.
    if args_cli.env_spacing is not None:
        env_cfg.scene.env_spacing = args_cli.env_spacing
    elif args_cli.record:
        env_cfg.scene.env_spacing = 30.0
        print(f"[INFO] --record: env_spacing raised to {env_cfg.scene.env_spacing} m so neighbouring "
              f"envs stay out of frame (override with --env_spacing).")

    if args_cli.record and args_cli.usd_path is None:
        args_cli.usd_path = RECORD_DEFAULT_USD
        print(f"[INFO] --record: defaulting --usd_path to {args_cli.usd_path}")

    # H1_ContactsamplerEnvCfg disables self-collision by default. With every joint driven by
    # an independent random velocity target (rather than a coordinated walking/IK policy),
    # limbs regularly swing straight through the torso/each other unopposed — nothing absorbs
    # that motion, so it reads as unnaturally powerful. Self-collision gives limbs something
    # to actually push against.
    env_cfg.scene.robot.spawn.articulation_props.enabled_self_collisions = True

    # To vary pelvis height/tilt (crouching) per episode, the root can't be a literal PhysX
    # fixed joint — that anchors at a single immutable pose set once at articulation creation
    # from init_state, so reset_to() writes to it would just get pulled straight back every
    # physics step. Unfix it here and instead hold it in place manually every step below
    # (write_root_pose_to_sim + zero root velocity to the per-episode sampled crouch/tilt
    # pose) — the same "kinematic pin" trick the original play_H1_IKPO.py used for its IK
    # phase, just re-asserting a *sampled* pose each episode instead of always the default one.
    env_cfg.scene.robot.spawn.articulation_props.fix_root_link = False

    # Cap actuator strength: H1_CFG's effort_limit_sim (legs/arms 300 N*m, feet 100 N*m) is
    # sized for a coordinated locomotion/IK policy that only ever asks for what a controlled
    # motion needs. Here every joint independently pursues its own random velocity target with
    # nothing arbitrating between them, so on contact the actuator can push with its full rated
    # torque — enough to send a struck object flying. Scaling every actuator group's
    # effort_limit_sim down directly bounds how hard any joint can ever push, independent of
    # how the position-target/velocity-target dynamics play out on impact.
    # `.replace()` into a fresh dict rather than mutating in place: env_cfg.scene.robot.actuators
    # is the SAME dict/ActuatorCfg objects as the module-level H1_CFG singleton (ArticulationCfg
    # .replace() only overrides the fields passed to it, so unlisted fields like `actuators` are
    # shared by reference) — mutating them here would silently scale H1_CFG for every other
    # consumer in the process too.
    env_cfg.scene.robot.actuators = {
        name: (actuator_cfg.replace(effort_limit_sim=actuator_cfg.effort_limit_sim * args_cli.effort_scale)
               if actuator_cfg.effort_limit_sim is not None else actuator_cfg)
        for name, actuator_cfg in env_cfg.scene.robot.actuators.items()
    }

    if args_cli.usd_path is not None:
        env_cfg.usd_path = args_cli.usd_path
        env_cfg.scene.aff_object.usd_path = args_cli.usd_path
        env_cfg.scene.aff_object.spawn.usd_path = args_cli.usd_path

    usd_for_obb = args_cli.usd_path or env_cfg.usd_path
    obj_obb = get_usd_local_obb(usd_for_obb)
    # H1's own footprint OBB, from a local collected copy of the robot USD (not the Nucleus
    # reference) so this doesn't need network access. Elbow links are excluded: their resting
    # position would otherwise skew the AABB (same reasoning as the original IKPO script).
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
    # robot.data.* tensors are indexed by. Resolve the mapping once so every per-joint tensor
    # we build below (velocity/position limits, targets) can be gathered into action order.
    body_joint_action_term = env.action_manager.get_term("body_joints")
    action_joint_names = body_joint_action_term._joint_names
    robot_joint_names = env.scene["robot"].data.joint_names
    action_to_artic = torch.tensor(
        [robot_joint_names.index(n) for n in action_joint_names], device=device, dtype=torch.long
    )

    # Warm-up: one hold-position step (target = current joint pos in action order, i.e. a
    # true no-op for the position-tracking actuators) so PhysX finishes cooking collision
    # meshes (convex decomposition) before anything else touches the sim.
    with torch.no_grad():
        env.step(env.scene["robot"].data.joint_pos[:, action_to_artic].clone())

    with torch.no_grad():
        _detaint_asset_buffers(env.scene["robot"])
        _detaint_asset_buffers(env.scene["aff_object"])

    # Per-joint actuator velocity/position limits (rad/s, rad), gathered into action order.
    # H1's actuators are ImplicitActuatorCfg (plain PD, unlike Anymal's learned ANYdrive net)
    # and don't set an explicit `velocity_limit`, so this falls back through Isaac Lab's own
    # actuator-init chain to the joint's hard max velocity as authored in the USD -- which H1's
    # USD doesn't author, leaving PhysX's ~5.9e36 rad/s default. Cap it at --max_joint_vel
    # (default: Anymal's 7.5 rad/s) so the random targets are actual velocities rather than
    # bang-bang commands to the joint limits.
    vel_limits = env.scene["robot"].data.soft_joint_vel_limits[:, action_to_artic].clone()
    vel_limits = vel_limits.clamp(max=args_cli.max_joint_vel)
    print(f"[INFO] Random joint velocity targets capped at {args_cli.max_joint_vel:.2f} rad/s.")
    pos_limits = env.scene["robot"].data.soft_joint_pos_limits[:, action_to_artic, :].clone()
    joint_vel_targets = torch.zeros_like(vel_limits)
    # Persistent PD position target, integrated from joint_vel_targets every step and re-seeded
    # to the actual joint pose at each respawn (see the main loop for why it must accumulate).
    joint_pos_target = env.scene["robot"].data.joint_pos[:, action_to_artic].clone()

    # ── Kinematic reach envelope: bound how far the object may spawn from the robot by the
    # robot's OWN, direction-dependent reach, not an isotropic constant. See
    # compute_reach_envelope()'s docstring for why this is an empirical FK sweep rather than an
    # analytic model — e.g. legs can't reach nearly as far behind the pelvis as in front
    # (asymmetric hip_pitch range), and barely reach sideways at all (bounded by hip_yaw's own
    # limited range, since the pelvis is kinematically pinned rather than free to turn).
    print(f"[INFO] Sweeping kinematic reach envelope ({env.num_envs} probes/batch)...")
    reach_angles, reach_radii = compute_reach_envelope(env, action_to_artic, pos_limits)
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

    if args_cli.spawn_area_jpg:
        save_spawn_area_jpg(env, robot_obb, obj_obb, spawn_gap, reach_angles, reach_radii, args_cli.spawn_area_jpg)

    # ── Transparent-background capture rig (no-op without --record) ───────────
    # Matte ground + per-env cameras parked in each env's OBJECT frame. Everything below --
    # spawning, joint targets, contact logging, resets -- is unchanged by it.
    capture = matte_capture.MatteCapture(env, args_cli, obj_obb, tag="h1_random_joint_vel")

    # H1_ContactsamplerEnvCfg is a ManagerBasedEnv (not RL): env.step() returns only
    # (obs, extras) — no reward/termination/done. spacing=0.1s (step_decimation=6 logged steps
    # of env.step_dt ~0.0167s each); history_length=5 slots -> 0.5s history window, matching
    # play_Anymal.py / play_Jackal.py / play_RF.py's random-joint-vel runs.
    logger = mdp.ContactLogger(
        env, buffer_size=300, history_length=5, step_decimation=12, gather_mode="random_joint_vel"
    )

    # World-frame root pose re-asserted every physics step (see the fix_root_link=False note
    # above) — this IS the pelvis's effective "fixed" pose for the episode, just sampled fresh
    # (height/tilt) at each reset instead of always being the default standing pose.
    pinned_root_pose = torch.zeros((num_envs, 7), device=device)
    zero_root_vel = torch.zeros((num_envs, 6), device=device)

    # ── Pitch-joint front/back bias ───────────────────────────────────────────
    # Restrict the PITCH joints only (hip_pitch/shoulder_pitch — the ones that swing a limb
    # forward/backward) to the sign that swings toward whichever side (front or back) the
    # object actually spawned on, instead of an equal chance of swinging away from it. Every
    # other joint (yaw/roll/knee/elbow/ankle/torso) is untouched. Unlike a left/right bias,
    # front/back is meaningful regardless of where the object ends up, so this applies to
    # every reset, not just ones where the object happens to land in front.
    #
    # ASSUMED sign convention, independently for hips and shoulders since they're mechanically
    # distinct joint types with no guarantee of sharing one (unlike a left/right mirrored pair
    # of the SAME joint type): "positive" hip_pitch swings the leg forward (flexion), and
    # "positive" shoulder_pitch swings the arm forward (flexion) too. If either looks backwards
    # once running (that limb leaning away from the object), flip the matching constant.
    HIP_PITCH_POSITIVE_IS_FORWARD = False
    SHOULDER_PITCH_POSITIVE_IS_FORWARD = True
    PITCH_JOINT_IS_HIP = {
        "left_hip_pitch": True, "right_hip_pitch": True,
        "left_shoulder_pitch": False, "right_shoulder_pitch": False,
    }
    pitch_joint_idx = torch.tensor(
        [action_joint_names.index(n) for n in PITCH_JOINT_IS_HIP], device=device, dtype=torch.long
    )
    # positive_moves_forward[k] == True  <=>  a POSITIVE velocity on pitch_joint_idx[k] swings
    # that limb toward +X (front), under the assumed per-joint-type conventions above.
    pitch_joint_is_hip = torch.tensor(list(PITCH_JOINT_IS_HIP.values()), device=device, dtype=torch.bool)
    positive_moves_forward = torch.where(
        pitch_joint_is_hip,
        torch.tensor(HIP_PITCH_POSITIVE_IS_FORWARD, device=device),
        torch.tensor(SHOULDER_PITCH_POSITIVE_IS_FORWARD, device=device),
    )

    # Articulation-order indices of both legs' sagittal joints ([left, right] per row) and their
    # soft limits, for the flat-foot spawn IK below. Both legs share limits, so the tighter of
    # the two is used for each.
    leg_joint_idx = torch.tensor(
        [[robot_joint_names.index(f"{side}_{j}") for side in ("left", "right")]
         for j in ("hip_pitch", "knee", "ankle")], device=device, dtype=torch.long,
    )                                                                                   # (3, 2)
    soft_limits = env.scene["robot"].data.soft_joint_pos_limits[0]                      # (J, 2)
    leg_limits = torch.stack(
        (soft_limits[leg_joint_idx, 0].max(dim=1).values, soft_limits[leg_joint_idx, 1].min(dim=1).values),
        dim=-1,
    )                                                                                   # (3, 2)

    def _apply_close_spawn(reset_ids: torch.Tensor) -> torch.Tensor:
        """Robot's pelvis gets a fresh random crouch height + forward tilt (root_pose below);
        the OBJECT gets moved to a fresh touching pose around it — the reverse of Anymal's
        script, since it's the (pinned) robot that stays roughly put here, not the object.
        Returns the object's robot-local (x, y, ...) reset poses, for the pitch-joint bias in
        _resample_joint_vel_targets below."""
        num = len(reset_ids)
        default_root = env.scene["robot"].data.default_root_state[reset_ids].clone()
        default_joints = env.scene["robot"].data.default_joint_pos[reset_ids].clone()
        # Crouch: pelvis height offset uniform in [-crouch_depth, 0] (0 = standing).
        # Tilt: forward pitch uniform in [0, pelvis_tilt_deg] (0 = upright), composed on top of
        # the default (upright) orientation rather than assumed to replace it outright.
        height_offset = -torch.rand(num, device=device) * args_cli.crouch_depth
        pitch_rad = torch.rand(num, device=device) * (args_cli.pelvis_tilt_deg * math.pi / 180.0)
        zeros = torch.zeros(num, device=device)
        tilt_quat = math_utils.quat_from_euler_xyz(zeros, pitch_rad, zeros)  # forward lean about +Y

        root_pose = default_root[:, 0:7].clone()
        root_pose[:, 2] += height_offset
        root_pose[:, 3:7] = math_utils.quat_mul(tilt_quat, default_root[:, 3:7])

        # Re-pose the legs so the soles sit flat just above the ground for this crouch/tilt
        # (standing joint angles would bury the feet, and depenetration would launch the pinned
        # robot into the object). Deep crouches the knees/ankles can't fold into get the pelvis
        # raised just enough to fit.
        hip_q, knee_q, ankle_q, pelvis_raise, leg_front_x = solve_flat_foot_legs(
            root_pose[:, 2], pitch_rad, leg_limits[0], leg_limits[1], leg_limits[2],
            max_raise=args_cli.crouch_depth,
        )
        root_pose[:, 2] += pelvis_raise
        default_joints[:, leg_joint_idx[0]] = hip_q.unsqueeze(1)
        default_joints[:, leg_joint_idx[1]] = knee_q.unsqueeze(1)
        default_joints[:, leg_joint_idx[2]] = ankle_q.unsqueeze(1)

        # A crouch puts the knees and feet well ahead of the standing-pose robot OBB (up to ~40
        # cm), so stretch the box's front edge per env to cover them (+ the OBB's own 1 cm
        # margin) -- otherwise the object can spawn right on top of a leg and get kicked away.
        # On top of that, an extra forward margin that scales with how deep this env actually
        # crouches (after any IK raise): 0 standing, --crouch_front_margin at crouch_depth.
        crouch_frac = ((-height_offset - pelvis_raise) / max(args_cli.crouch_depth, 1e-6)).clamp(0.0, 1.0)
        robot_front_x = leg_front_x + 0.01 + crouch_frac * args_cli.crouch_front_margin
        # With --record, spawns that would hide the robot behind the object from the camera are
        # redrawn (a plain single draw otherwise).
        obj_reset_poses = capture.sample_visible_spawns(
            lambda idx: generate_touching_poses(
                env, robot_obb, obj_obb, len(idx), gap=spawn_gap, reach_angles=reach_angles,
                reach_radii=reach_radii, robot_front_x=robot_front_x[idx],
            ),
            num, root_pose[:, :2],
        )

        reset_state = {
            "articulation": {
                "robot": {
                    "root_pose":      root_pose,
                    "root_velocity":  torch.zeros((num, 6), device=device),
                    "joint_position": default_joints,
                    "joint_velocity": torch.zeros_like(default_joints),
                }
            },
            "rigid_object": {
                "aff_object": {
                    "root_pose":     obj_reset_poses,
                    "root_velocity": torch.zeros((num, 6), device=device),
                }
            },
            "deformable_object": {},
            "gripper": {},
        }
        env.reset_to(reset_state, env_ids=reset_ids, is_relative=True)

        # Snapshot the freshly-reset WORLD-frame root pose (reset_to's root_pose above is
        # env-local, is_relative=True) so it can be re-applied every step in the main loop
        # below to hold the pelvis at this episode's sampled crouch/tilt.
        pinned_root_pose[reset_ids] = env.scene["robot"].data.root_pose_w[reset_ids].clone()

        return obj_reset_poses

    # Action-order mask of the leg joints, for --no_leg_vel_prob.
    is_leg_joint = torch.tensor(
        [any(k in n for k in ("hip", "knee", "ankle")) for n in action_joint_names], device=device
    )
    print(f"[INFO] Leg joints (zeroed with p={args_cli.no_leg_vel_prob:g}): "
          f"{[n for n, m in zip(action_joint_names, is_leg_joint.tolist()) if m]}")

    def _resample_joint_vel_targets(reset_ids: torch.Tensor, obj_reset_poses: torch.Tensor):
        num = len(reset_ids)
        unit = torch.rand(num, vel_limits.shape[1], device=device) * 2.0 - 1.0  # U[-1, 1)
        sampled = unit * vel_limits[reset_ids]

        object_is_front = obj_reset_poses[:, 0] > 0.0  # object local +X (robot forward) vs -X (back)
        # want_positive[env, k]: should pitch_joint_idx[k] be forced positive for this env?
        # Applied unconditionally (both front- and back-spawning envs), unlike the old
        # left/right roll bias -- front/back is a meaningful target either way.
        want_positive = object_is_front.unsqueeze(1) == positive_moves_forward.unsqueeze(0)  # (num, 4)
        pitch_vals = sampled[:, pitch_joint_idx]                                             # (num, 4)
        sampled[:, pitch_joint_idx] = torch.where(want_positive, pitch_vals.abs(), -pitch_vals.abs())

        # With probability --no_leg_vel_prob, freeze this episode's legs at their spawn pose.
        legs_still = torch.rand(num, device=device) < args_cli.no_leg_vel_prob
        sampled[legs_still.unsqueeze(1) & is_leg_joint.unsqueeze(0)] = 0.0

        joint_vel_targets[reset_ids] = sampled
        # Restart the integrated position target from the freshly-reset joint pose, so a new
        # episode doesn't inherit the previous episode's accumulated (possibly wound-up) target.
        joint_pos_target[reset_ids] = env.scene["robot"].data.joint_pos[reset_ids][:, action_to_artic]

    all_ids = torch.arange(num_envs, device=device)
    _obj_poses = _apply_close_spawn(all_ids)
    _resample_joint_vel_targets(all_ids, _obj_poses)
    logger.reset_idx(all_ids)
    # Objects are now at their first touching poses: frame them.
    capture.place_cameras()
    # Render settings get partially reset while the renderer initialises, so re-assert them
    # once the first frames have been pumped.
    capture.apply_render_settings()

    # Every env is already mid-episode-1 from the spawn above; each subsequent respawn (contact,
    # timeout, or stall) below starts a fresh one for that env. Logged to metadata.csv so a run's
    # contact YIELD (contacts / episode) is comparable across runs/robots.
    total_episodes = num_envs

    # Fixed per-episode timeout (steps). ManagerBasedEnv has no termination_manager/auto-reset
    # (that's an RL-env-only concept) — env.step() never reports "done" — so without a
    # fallback here an env that never happens to touch the object on its current random
    # velocities would run forever. Randomised start so envs don't all time out in lockstep.
    MAX_EPISODE_DURATION_S = 3.0
    max_ticks = max(1, int(MAX_EPISODE_DURATION_S / dt))
    env_ticker = torch.randint(0, max_ticks, (num_envs,), device=device, dtype=torch.long)

    # ── End-effector stall tracking ───────────────────────────────────────────
    # A joint can vibrate — nonzero velocity every single step, but no net displacement — which
    # an instantaneous-velocity threshold can't tell apart from real progress. Track the 4 end
    # effectors' actual WORLD positions instead: ref_tip_pos is a snapshot taken the last time
    # any of them moved more than --stall_move_threshold_cm from it, and no_movement_ticker
    # counts consecutive steps since that snapshot with no such movement. Once that holds for
    # --stall_grace_s with no contact registered, the episode is cut short.
    body_names = env.scene["robot"].data.body_names
    tip_idx = torch.tensor(
        [body_names.index(n) for n in ("left_ankle_link", "right_ankle_link", "left_elbow_link", "right_elbow_link")],
        device=device, dtype=torch.long,
    )
    stall_move_threshold_m = args_cli.stall_move_threshold_cm / 100.0
    stall_grace_ticks = max(1, int(args_cli.stall_grace_s / dt))
    no_movement_ticker = torch.zeros(num_envs, dtype=torch.long, device=device)
    ref_tip_pos = env.scene["robot"].data.body_pos_w[:, tip_idx, :].clone()  # (num_envs, 4, 3)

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

            with torch.inference_mode():
                # ── Evaluate contacts for THIS step ──
                # envs_with_no_contacts_ever: per env, True iff no sensor has registered a
                # contact at all yet this episode (see ContactLogger.step()) — used below to
                # gate the early-respawn-on-stall check so it never fires for an env that's
                # mid-contact (that gets handled by envs_to_reset itself instead).
                # (this script never sets spawn_guard_steps, so envs_to_reset == the logger's new
                # envs_logged return here -- counting stays as it was, see ContactLogger.step())
                envs_to_reset, envs_with_no_contacts_ever, envs_logged = logger.step()

                # Which body parts the logged contacts were made with (only needed to sort the
                # capture into per-part clips). Read NOW: the touch sits in the oldest history
                # slot, which the reset_idx() below wipes. Primary part = first touching sensor,
                # the same rule ContactLogger uses to name the CONTACTLOG entry.
                contact_parts = matte_capture.contact_parts_from_logger(capture, logger, envs_logged)

                contacts_this_step = int(envs_to_reset.sum().item())
                if contacts_this_step > 0:
                    total_contacts += contacts_this_step
                    pbar.update(contacts_this_step)

                reset_mask = envs_to_reset.clone()
                timed_out = env_ticker > max_ticks
                reset_mask |= timed_out

                # Each env's per-joint random velocity target is held constant for the whole
                # episode (resampled below only for envs about to respawn). H1's actuators are
                # position-tracking PD (see note above), so a constant velocity is commanded
                # by continuously advancing a PERSISTENT position target: target += vel * step_dt,
                # clamped to the joint's own USD position limits so it never asks for an
                # unreachable pose. It must accumulate rather than be re-anchored to the current
                # joint pos each step: re-anchoring caps the PD error at vel*dt (<=0.125 rad), so a
                # limb blocked by the object pushed with only Kp*vel*dt (~25 N*m hip/knee, ~2.5 N*m
                # ankle) and --effort_scale never bound. Accumulated, a blocked joint's error keeps
                # growing until the effort limit caps its push.
                joint_pos_target += joint_vel_targets * dt
                joint_pos_target.clamp_(min=pos_limits[..., 0], max=pos_limits[..., 1])
                env.step(joint_pos_target)

                # Re-pin the pelvis to this episode's sampled crouch/tilt pose every step — the
                # root is a free body now (fix_root_link=False), so gravity/reaction forces from
                # the physics step just applied would otherwise let it fall or drift.
                env.scene["robot"].write_root_pose_to_sim(pinned_root_pose)
                env.scene["robot"].write_root_velocity_to_sim(zero_root_vel)

                # Early respawn once every end effector has gone nowhere for a while — net
                # displacement from ref_tip_pos, not instantaneous joint velocity, so a joint
                # vibrating in place (nonzero speed every step, zero net progress) doesn't read
                # as "moving". Whenever ANY end effector strays more than
                # --stall_move_threshold_cm from ref_tip_pos, that becomes the new reference and
                # the ticker resets — so a robot making steady progress never trips this, only
                # one that's truly gone nowhere for the full --stall_grace_s window.
                tip_pos = env.scene["robot"].data.body_pos_w[:, tip_idx, :]           # (num_envs, 4, 3)
                tip_disp = torch.norm(tip_pos - ref_tip_pos, dim=-1)                  # (num_envs, 4)
                moved_enough = (tip_disp > stall_move_threshold_m).any(dim=1)         # (num_envs,)
                no_movement_ticker = torch.where(
                    moved_enough, torch.zeros_like(no_movement_ticker), no_movement_ticker + 1
                )
                ref_tip_pos = torch.where(moved_enough.view(-1, 1, 1), tip_pos, ref_tip_pos)
                stalled = (no_movement_ticker >= stall_grace_ticks) & envs_with_no_contacts_ever
                reset_mask |= stalled

                env_ticker += 1

                if reset_mask.any():
                    ids = reset_mask.nonzero(as_tuple=True)[0]
                    total_episodes += len(ids)
                    # File each ending episode's frames before the respawn: contact clips go to
                    # contacts/<body_part>/, the rest are dropped (or kept with --keep_no_contact).
                    if capture.enabled and capture.sort_by_contact:
                        reasons = {i: ("stall" if bool(stalled[i]) else "timeout" if bool(timed_out[i]) else "other")
                                   for i in ids.tolist() if i not in contact_parts}
                        capture.end_episodes(ids, contact_parts, reasons)
                    obj_poses = _apply_close_spawn(ids)
                    _resample_joint_vel_targets(ids, obj_poses)
                    logger.reset_idx(ids)
                    env_ticker[ids] = 0
                    no_movement_ticker[ids] = 0
                    ref_tip_pos[ids] = env.scene["robot"].data.body_pos_w[ids][:, tip_idx, :]
                    # Object teleported: re-park those envs' cameras in its new frame, so the
                    # shot stays identical across envs and episodes.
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

    logger.flush()
    capture.close()
    env.close()

    # ── Parse contact log ──
    if args_cli.record:
        # A capture run films four envs with a hand-picked object for a few hundred episodes;
        # folding that into contact_data/ would pollute the dataset with a wildly skewed
        # per-object sample. Skip the parse handoff entirely.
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
