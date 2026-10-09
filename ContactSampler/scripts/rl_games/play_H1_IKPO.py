# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to gather contacts with H1, running a pre-trained RSL-RL walking policy first, then
switching ALL environments over to cuRobo IK for arm/hand contacts partway through the run.

The run has two sequential global phases, both inside the same simulation/environment (no
teardown in between):
  - WALK phase: every env runs the pre-trained locomotion policy from the start. The pelvis is
    free-floating (no re-pinning), the object spawns in a forward cone (side="front") using the
    OBB touching-pose math, set back along the robot's forward axis so it has room to accelerate,
    and a fixed forward velocity command drives the policy every physics step. This phase always
    works regardless of object shape, so it runs first to guarantee leg/foot contacts are banked
    before spending budget on arm reaching.
  - IK phase: cycles lh/rh (left/right hand) cuRobo IK solvers only — no leg/ankle IK. Legs stay
    at their default bent, human-like standing pose (from H1_ContactsamplerEnvCfg.init_state) for
    the whole IK phase; leg/foot contact logging is disabled once this phase takes over (it was
    already handled by the WALK phase above). Pelvis held fixed in place every step
    (write_root_pose_to_sim + zero root velocity), object spawned with the existing OBB
    touching-pose hemisphere/side logic. Not every object allows a reachable arm/hand contact —
    if every limb type's failure rate gets too high (see limbs_idx_to_ignore/MIN_EVAL_ATTEMPTS
    below), the run stops early with whatever contacts were already gathered rather than
    burning the rest of the step budget on an unreachable object.

The switch happens once --leg_switch_pct percent of --contacts_to_generate have been logged
(default: switch at 50%, i.e. walking gathers the first half, IK gathers the second half).

Command:
python scripts/rl_games/play_H1_IKPO.py --num_envs=64 --headless --usd_path=<obj.usd> \
    --leg_switch_pct=80 --walk_policy_path=<policy.pt>
"""

"""Launch Isaac Sim Simulator first."""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(_p for _p in _pl.Path(__file__).resolve().parents if (_p / "project_config.json").exists())))
from synreach_config import cfg
import argparse
import sys
from time import time
import torch
import os
from PIL import Image  # Ensure 'Pillow' is installed
import numpy as np
from isaaclab.app import AppLauncher
import random
import math
from tqdm import tqdm


sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
)

# add argparse arguments
parser = argparse.ArgumentParser(description="Gather H1 contacts using IK (arms/legs) + a walking policy (legs).")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--bounding_radius", type=float, default=0.0, help="Bounding radius of the object for spawning purposes.")
parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")

parser.add_argument("--agent", type=str, default="env_cfg_entry_point", help="Name of the RL agent configuration entry point.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--use_pretrained_checkpoint", action="store_true", help="Use the pre-trained checkpoint from Nucleus.")
parser.add_argument("--usd_path", type=str, default=str(cfg["objects_root"] / "Assets/ArchVis/Residential/Furniture/Chairs/Bevo_Ottoman.usd"), help="Path to the USD file for the object in the environment.")

parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--contacts_to_generate", type=int, default=10, help="Number of contacts to gather before terminating the simulation.")
parser.add_argument("--dry_run", action="store_true", default=False, help="Parse arguments and exit without running the simulation loop.")
parser.add_argument("--DEBUG_MODE", action="store_true", default=False, help="Enable debug mode with verbose logging.")

# --- New: walking policy controls ---
parser.add_argument("--leg_switch_pct", type=float, default=50.0, help="Percent of --contacts_to_generate after which ALL envs switch from the walking policy to arm/hand IK.")
parser.add_argument(
    "--walk_policy_path",
    type=str,
    default=str(cfg["h1_policy"]),
    help="Path to the exported JIT walking policy (policy.pt).",
)
parser.add_argument("--walk_lin_vel_x", type=float, default=0.6, help="Fixed forward velocity command (m/s) for the walking policy.")
parser.add_argument("--walk_front_half_angle_deg", type=float, default=30.0, help="Half-angle (deg) of the forward cone the object may spawn in for WALK envs, straddling the robot's local +X axis.")
parser.add_argument("--walk_spawn_setback", type=float, default=0.3, help="Distance (m) to spawn the robot back along its own -X axis for WALK envs, giving it room to accelerate before reaching the object.")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args


# 2. Launch Simulator
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# 3. Isaac Lab/curobo/ Project Imports

from curobo.types.math import Pose
from curobo.types.base import TensorDeviceType
from curobo.types.robot import RobotConfig
from curobo.util_file import get_robot_configs_path, join_path, load_yaml
from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig
from curobo.rollout.cost.pose_cost import PoseCostMetric
tensor_args = TensorDeviceType()

from isaaclab.envs import ManagerBasedEnv
import isaaclab.sim as sim_utils
from isaaclab.utils.math import quat_apply
from isaaclab.utils.buffers import TimestampedBuffer
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from source.ContactSampler.ContactSampler.tasks.manager_based.contactsampler import mdp

joint_names = [
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
    "torso",
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow"
]

import torch
import math


def generate_touching_poses(env, obb_robot, obb_object, num_poses, limb=None, side=None, front_half_angle=None):
    """
    Calculates `num_poses` touching configurations between a fixed robot rectangle
    and a randomly rotated object rectangle.

    Placement is sampled uniformly by arc length along the boundary of the Minkowski
    sum of the two rectangles (an octagon), rather than uniformly by angle from the
    origin. Angle-uniform sampling is biased: equal angle slices sweep unequal amounts
    of boundary, over-sampling corners/short edges and under-sampling long edges.

    side="left"/"right" restrict placement to the boundary chain with y > 0 / y < 0.
    side="front" restricts placement to the boundary chain within a cone straddling the
    robot's local +X axis (angle 0), of total angular width 2 * front_half_angle, for
    use with the walking policy which can only approach an object by walking (roughly)
    forward. In all cases the restriction only picks *which* stretch of boundary is
    eligible; the point within that stretch is still arc-length uniform.
    """
    device = env.device
    w1 = float(obb_robot["width"])
    h1 = float(obb_robot["height"])
    w2 = float(obb_object["width"])
    h2 = float(obb_object["height"])
    r2 = float(obb_object.get("angle_offset", 0.0))

    x_max = w1 / 2.0
    x_min = -w1 / 2.0
    y_max = h1 / 2.0
    y_min = -h1 / 2.0

    if limb is not None and ("arm" in limb or limb in ["la", "ra"]):
        x_max += 0.20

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

    # 2. Sort the 8 normals by angle (per-pose, since object rotation shuffles their
    # order relative to the fixed robot normals) to walk the octagon boundary in order.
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

    # 4. Cumulative arc length around the boundary (edge i runs from vertex i to i+1).
    vx_next = torch.roll(vx, -1, dims=1)
    vy_next = torch.roll(vy, -1, dims=1)
    edge_len = torch.sqrt((vx_next - vx) ** 2 + (vy_next - vy) ** 2 + 1e-12)
    cum_len = torch.cumsum(edge_len, dim=1)
    perimeter = cum_len[:, -1:]
    seg_start = cum_len - edge_len  # arc length at the start of each edge

    # 5. Determine, per edge, which fraction of it lies within the requested side/cone,
    # as an eligible [lo, hi] arc-length sub-range (both in [0, edge_len]).
    if side in ("left", "right"):
        # Split each edge against the line y = 0.
        sign = 1.0 if side == "left" else -1.0
        f0 = sign * vy
        f1 = sign * vy_next
        eligible = (f0 >= 0) | (f1 >= 0)
        # Where the edge crosses y=0, clip to the eligible half.
        crosses = (f0 * f1) < 0
        cross_frac = torch.where(crosses, f0 / (f0 - f1 + 1e-12), torch.zeros_like(f0))
        lo = torch.where(crosses & (f0 < 0), cross_frac * edge_len, torch.zeros_like(edge_len))
        hi = torch.where(crosses & (f1 < 0), cross_frac * edge_len, edge_len)
        lo = torch.where(eligible, lo, torch.zeros_like(edge_len))
        hi = torch.where(eligible, hi, torch.zeros_like(edge_len))
    elif side == "front":
        # The cone is the intersection of two half-planes through the origin (valid since
        # 2*half_angle < pi): angle >= lo_bound, and angle <= hi_bound. Clip each edge's
        # parameter range t in [0, 1] against both half-planes directly (Cyrus-Beck style),
        # rather than testing endpoint sign: an edge whose BOTH endpoints lie outside the
        # cone can still have a middle sub-segment inside it (e.g. the robot's own front
        # face, which is often wider than the cone as seen from the origin) -- endpoint-sign
        # crossing detection misses that case entirely and marks the whole edge ineligible,
        # which silently zeroed out the eligible region for every reset.
        half_angle = front_half_angle if front_half_angle is not None else (math.pi / 6.0)
        lo_bound, hi_bound = -half_angle, half_angle
        dvx = vx_next - vx
        dvy = vy_next - vy

        def clip_to_halfplane(t_lo, t_hi, f0, fD):
            # Half-plane condition: f(P(t)) >= 0, with f linear in t: f0 + t * fD.
            eps = 1e-12
            boundary_t = -f0 / torch.where(fD.abs() > eps, fD, torch.full_like(fD, eps))
            new_lo = torch.where(fD > eps, torch.maximum(t_lo, boundary_t), t_lo)
            new_hi = torch.where(fD < -eps, torch.minimum(t_hi, boundary_t), t_hi)
            # Edge parallel to the boundary and entirely on the outside: no eligible t.
            degenerate_out = (fD.abs() <= eps) & (f0 < 0)
            new_lo = torch.where(degenerate_out, torch.ones_like(t_lo), new_lo)
            new_hi = torch.where(degenerate_out, torch.zeros_like(t_hi), new_hi)
            return new_lo, new_hi

        # angle >= lo_bound  <=>  cos(lo_bound)*y - sin(lo_bound)*x >= 0
        f0_lo = math.cos(lo_bound) * vy - math.sin(lo_bound) * vx
        fD_lo = math.cos(lo_bound) * dvy - math.sin(lo_bound) * dvx
        t_lo, t_hi = clip_to_halfplane(torch.zeros_like(edge_len), torch.ones_like(edge_len), f0_lo, fD_lo)

        # angle <= hi_bound  <=>  -(cos(hi_bound)*y - sin(hi_bound)*x) >= 0
        f0_hi = -(math.cos(hi_bound) * vy - math.sin(hi_bound) * vx)
        fD_hi = -(math.cos(hi_bound) * dvy - math.sin(hi_bound) * dvx)
        t_lo, t_hi = clip_to_halfplane(t_lo, t_hi, f0_hi, fD_hi)

        t_lo = torch.clamp(t_lo, 0.0, 1.0)
        t_hi = torch.clamp(t_hi, 0.0, 1.0)
        lo = t_lo * edge_len
        hi = t_hi * edge_len
    else:
        lo = torch.zeros_like(edge_len)
        hi = edge_len

    span = torch.clamp(hi - lo, min=0.0)
    eligible_len = torch.cumsum(span, dim=1)
    total_eligible = eligible_len[:, -1:]
    eligible_start = eligible_len - span  # eligible arc length consumed before this edge

    # 6. Sample a target arc-length position uniformly within the eligible length, find
    # which edge it lands on, and interpolate the boundary point on that edge.
    target = torch.rand(num_poses, 1, device=device) * total_eligible
    on_edge = (target >= eligible_start) & (target < eligible_start + span)
    # Guard the (probability-zero) case where rounding leaves no edge selected.
    on_edge = on_edge | ((eligible_start + span) >= total_eligible) & (target >= eligible_start)
    first_hit = torch.argmax(on_edge.float(), dim=1, keepdim=True)

    local_pos = lo.gather(1, first_hit) + (target - eligible_start.gather(1, first_hit))
    frac = local_pos / edge_len.gather(1, first_hit).clamp(min=1e-9)

    vx0 = vx.gather(1, first_hit)
    vy0 = vy.gather(1, first_hit)
    vx1 = vx_next.gather(1, first_hit)
    vy1 = vy_next.gather(1, first_hit)

    x = (vx0 + frac * (vx1 - vx0)).squeeze(1)
    y = (vy0 + frac * (vy1 - vy0)).squeeze(1)
    z = torch.zeros(num_poses, device=device)

    qw = torch.cos(thetas / 2.0)
    qx = torch.zeros(num_poses, device=device)
    qy = torch.zeros(num_poses, device=device)
    qz = torch.sin(thetas / 2.0)

    return torch.stack([x, y, z, qw, qx, qy, qz], dim=1)


def get_usd_local_obb(usd_path: str, target_prim: str = None, ignore_prim: list[str] = None, margin: float = 0.01, plot: bool = True, force_angle: bool = False):
    from pxr import Usd, UsdGeom
    import numpy as np
    from scipy.spatial import ConvexHull

    stage = Usd.Stage.Open(usd_path, Usd.Stage.LoadAll)
    if not stage:
        print(f"Error: Could not open stage at {usd_path}")
        return None

    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    time_code = Usd.TimeCode.Default()

    all_points = []

    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.PointBased):
            path_str = str(prim.GetPath())

            if target_prim and target_prim not in path_str:
                continue

            if ignore_prim and any(ignore in path_str for ignore in ignore_prim):
                print(f"[SKIPPED] {path_str}")
                continue

            mesh = UsdGeom.PointBased(prim)
            points = mesh.GetPointsAttr().Get()

            if points:
                print(f"[ADDED MESH] {path_str}")

                xformable = UsdGeom.Xformable(prim)
                transform_matrix = np.array(xformable.ComputeLocalToWorldTransform(time_code))

                points_np = np.array(points)
                points_homo = np.column_stack((points_np, np.ones(len(points_np))))
                points_world_homo = points_homo @ transform_matrix

                matrix_scale = np.linalg.norm(transform_matrix[0, :3])
                scale_factor = meters_per_unit
                if meters_per_unit < 1.0 and np.isclose(matrix_scale, meters_per_unit, atol=1e-3):
                    scale_factor = 1.0

                points_world = points_world_homo[:, :3] * scale_factor
                all_points.append(points_world)
            else:
                print(f"[DEBUG] Mesh found but no points accessible: {path_str}")

    if not all_points:
        print(f"[ERROR] No valid mesh points found in {usd_path}")
        return None

    pts = np.vstack(all_points)
    obj_height = np.max(pts, axis=0)[2] - np.min(pts, axis=0)[2]
    pts_2d = pts[:, :2]

    best_obb = {}

    if force_angle:
        angle = 0.0
        R = np.array([[1.0, 0.0], [0.0, 1.0]])
        b_min = np.min(pts_2d, axis=0)
        b_max = np.max(pts_2d, axis=0)

        centroid = (b_min + b_max) / 2.0

        best_obb = {
            'centroid': centroid,
            'angle_offset': angle,
            'rotation_matrix': R,
            'width': (b_max[0] - b_min[0]) + 2 * margin,
            'height': (b_max[1] - b_min[1]) + 2 * margin,
            'object_height': obj_height
        }
    else:
        hull = ConvexHull(pts_2d)
        hull_pts = pts_2d[hull.vertices]

        min_area = float('inf')
        epsilon = 1e-5

        for i in range(len(hull_pts)):
            p1, p2 = hull_pts[i], hull_pts[(i + 1) % len(hull_pts)]
            angle = np.arctan2(p2[1] - p1[1], p2[0] - p1[0])

            if angle > np.pi / 2:
                angle -= np.pi
            elif angle < -np.pi / 2:
                angle += np.pi

            R = np.array([[np.cos(angle), np.sin(angle)],
                          [-np.sin(angle), np.cos(angle)]])
            rot_pts = pts_2d @ R.T

            b_min, b_max = np.min(rot_pts, axis=0), np.max(rot_pts, axis=0)
            area = (b_max[0] - b_min[0]) * (b_max[1] - b_min[1])

            is_smaller_area = area < (min_area - epsilon)
            is_tied_area = abs(area - min_area) <= epsilon
            is_better_angle = is_tied_area and best_obb and abs(angle) < abs(best_obb.get('angle_offset', float('inf')))

            if is_smaller_area or is_better_angle:
                min_area = area
                c_rot = (b_min + b_max) / 2.0
                centroid = c_rot @ R

                best_obb = {
                    'centroid': centroid,
                    'angle_offset': angle,
                    'rotation_matrix': R,
                    'width': (b_max[0] - b_min[0]) + 2 * margin,
                    'height': (b_max[1] - b_min[1]) + 2 * margin,
                    'object_height': obj_height
                }

    print(f"Best OBB for {usd_path} - Centroid: {best_obb['centroid']}, Angle (deg): {np.degrees(best_obb['angle_offset'])}, Width: {best_obb['width']}, Height: {best_obb['height']}")

    return best_obb


def get_cooked_convex_pieces_local(object_prim_path: str, usd_path: str = None):
    """Query PhysX's cooked convex-decomposition pieces for every mesh under `object_prim_path`.

    Must be called after the simulation has stepped at least once (PhysX collision
    cooking only completes once the scene is running). Returns a list of trimesh
    ``Trimesh`` convex hulls, one per cooked convex piece, expressed in the local
    frame of `object_prim_path` (i.e. with that prim's own transform divided out --
    a rigid body's collision geometry is defined relative to its own root, so this
    matches the frame `env.scene["aff_object"].data.root_pos_w/root_quat_w` moves).

    PhysX cooks convex data in the units the source USD was authored in (e.g. cm for
    assets authored with metersPerUnit=0.01), not in the composed stage's meters. Pass
    `usd_path` (the object's own source file) to read its authored metersPerUnit and
    rescale the cooked vertices into meters, matching the rest of the sim (env origins,
    IK solver, root_pos_w).
    """
    import trimesh
    from pxr import Usd, UsdGeom
    import omni.physx
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    object_prim = stage.GetPrimAtPath(object_prim_path)
    if not object_prim.IsValid():
        raise RuntimeError(f"Object prim not found at {object_prim_path}")

    object_to_world = np.array(
        UsdGeom.Xformable(object_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    )

    verts_scale = 1.0
    if usd_path is not None:
        source_stage = Usd.Stage.Open(usd_path)
        if source_stage:
            verts_scale = UsdGeom.GetStageMetersPerUnit(source_stage)

    physx = omni.physx.get_physx_cooking_interface()

    mesh_prims = [p for p in Usd.PrimRange(object_prim) if p.IsA(UsdGeom.Mesh)]

    pieces = []
    for mesh_i, prim in enumerate(mesh_prims):
        mesh_path = str(prim.GetPath())
        num_convex = physx.get_nb_convex_mesh_data(mesh_path)
        if num_convex == 0:
            print(f"[WARNING] No cooked convex data for {mesh_path} (is the sim running?)")
            continue

        # mesh_to_world maps raw cooked-mesh vertices straight to world-space METERS (its
        # scale component, e.g. 0.0100, bakes in the raw-units -> meters conversion, read
        # live off the composed stage). We want the result expressed relative to the
        # object's root but still in METERS -- i.e. just subtract the object's own
        # world-space position/orientation, NOT `world_to_object` (which maps world-meters
        # back into the object's raw pre-scale local units via its inverted ~100x scale,
        # corrupting the translation once composed with already-meter-scale points).
        mesh_to_world = np.array(
            UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        )
        object_pos_w = object_to_world[3, :3]
        object_rot_w = object_to_world[:3, :3] / np.linalg.norm(object_to_world[0, :3])  # unit rotation only

        for convex_idx in range(num_convex):
            data = physx.get_convex_mesh_data(mesh_path, convex_idx)
            raw_verts = np.array(data["vertices"], dtype=np.float64).reshape(-1, 3)
            if raw_verts.shape[0] < 4:
                continue
            verts_homo = np.column_stack((raw_verts, np.ones(len(raw_verts))))
            verts_world = (verts_homo @ mesh_to_world)[:, :3]
            # De-rotate and de-translate by the object's own world pose (meters in, meters out).
            verts_object = (verts_world - object_pos_w) @ object_rot_w
            pieces.append(trimesh.Trimesh(vertices=verts_object).convex_hull)

    if not pieces:
        raise RuntimeError(f"No cooked convex pieces found under {object_prim_path}")
    return pieces


def sample_points_inside_convex_pieces(pieces, num_points: int, device, batch_multiplier: int = 4):
    """Rejection-sample `num_points` [x, y, z] points inside the union of convex pieces.

    :param pieces: list of trimesh Trimesh convex hulls (local object frame).
    :param num_points: number of interior points to return.
    :param batch_multiplier: how many candidate points to draw per piece batch,
        relative to how many are still needed (accounts for a piece's volume being
        smaller than its own bounding box).
    :return: torch tensor of shape (num_points, 3) in the object's local frame.

    Samples per-piece (weighted by volume) instead of testing every candidate against
    every piece: with hundreds of convex pieces, rejection-sampling the shared union
    bounding box means each candidate point pays `piece.contains()` once per piece
    (O(num_points * num_pieces) hull tests), which is prohibitively slow. Sampling a
    piece first and only testing containment against that one piece drops this to
    O(num_points) hull tests.
    """
    volumes = np.array([p.volume for p in pieces])
    piece_probs = volumes / volumes.sum()

    collected = []
    total = 0
    while total < num_points:
        remaining = num_points - total
        batch = max(remaining * batch_multiplier, 1000)
        piece_idx = np.random.choice(len(pieces), size=batch, p=piece_probs)

        hits = []
        for pi in np.unique(piece_idx):
            piece = pieces[pi]
            n = int((piece_idx == pi).sum())
            candidates = np.random.uniform(piece.bounds[0], piece.bounds[1], size=(n, 3))
            inside = piece.contains(candidates)
            hits.append(candidates[inside])
        hits = np.concatenate(hits, axis=0) if hits else np.empty((0, 3))

        if hits.shape[0] > remaining:
            hits = hits[:remaining]
        collected.append(hits)
        total += hits.shape[0]

    points = np.concatenate(collected, axis=0)
    return torch.tensor(points, dtype=torch.float32, device=device)


import matplotlib
matplotlib.use('Agg')

from isaaclab.utils.math import quat_apply


def main():
    # 4. Environment Configuration
    from source.ContactSampler.ContactSampler.tasks.manager_based.contactsampler.H1_contactsampler_env_cfg import H1_ContactsamplerEnvCfg
    env_cfg = H1_ContactsamplerEnvCfg()

    MAX_EPISODE_DURATION = 3
    # Walking envs need more time to close the distance than the quasi-static IK envs.
    # NOTE: env_ticker increments once per env.step() call, i.e. once per *control* step
    # (env.step_dt = sim.dt * decimation = 0.02s), not once per physics substep
    # (env.physics_dt = sim.dt = 0.005s). The timeout comparisons below divide by
    # env.step_dt accordingly -- previously they divided by env.physics_dt, which made
    # every episode run decimation=4x longer than this constant says (16s instead of 4s
    # here), giving the walk policy enough rope to blow straight past the object and
    # wander for ~12s before ever getting reset. Lowered slightly on top of that fix so a
    # timed-out walk episode gets recycled quickly instead of drifting once it's missed.
    MAX_WALK_EPISODE_DURATION = 3.0

    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = random.randint(1, 1000000)

    # The walking policy (RSL-RL H1VelObject) was trained at sim.dt=0.005, decimation=4
    # (50 Hz control). Match that here so the locomotion gait behaves as trained; this does
    # not materially affect the quasi-static IK envs.
    env_cfg.sim.dt = 0.005
    env_cfg.decimation = 4
    env_cfg.sim.render_interval = env_cfg.decimation

    # The walking policy needs a free-floating base. The base ContactsamplerSceneCfg fixes
    # the robot's root to the world (fine for stationary arm/leg-IK reaching), so unfix it here.
    env_cfg.scene.robot.spawn.articulation_props.fix_root_link = False

    if args_cli.usd_path is not None:
        clean_usd_path = args_cli.usd_path
        env_cfg.usd_path = clean_usd_path
        env_cfg.scene.aff_object.usd_path = clean_usd_path
        env_cfg.scene.aff_object.spawn.usd_path = clean_usd_path
        print(f"[INFO] Using Object USD: {clean_usd_path}")

    obj_obb = get_usd_local_obb(args_cli.usd_path)
    robot_obb = get_usd_local_obb(usd_path=str(cfg["robots_root"] / "Collected_h1/h1.usd"), ignore_prim=["/h1/left_elbow_link", "/h1/right_elbow_link"], force_angle=True)

    print(f"obj_obb: {obj_obb}")
    print(f"robot_obb: {robot_obb}")

    # 5. Create Environment
    env = ManagerBasedEnv(cfg=env_cfg)

    # Warm-up step: PhysX only finishes cooking collision meshes (convex decomposition)
    # once the simulation has run at least one physics step.
    num_dof_warmup = len(env.scene["robot"].data.joint_names)
    with torch.no_grad():
        env.step(torch.zeros((env.num_envs, num_dof_warmup), device=env.device))

    # De-taint every lazily-fetched asset data buffer before the main loop's first forced
    # reset_to() call (see the `timestep == 0` block below, which resets every env
    # immediately instead of waiting out MAX_EPISODE_DURATION on the very first episode).
    #
    # ArticulationData/RigidObjectData properties like `root_link_pose_w`, `joint_pos`, etc.
    # are `TimestampedBuffer`s that lazily refetch straight from the PhysX GPU Tensor API
    # (e.g. `root_physx_view.get_root_transforms()`) on first read after each sim step.
    # Tensors handed back by that C++ tensor-view binding come back as PyTorch "inference
    # tensors", and inference-tensor status is VIRAL: every op consuming one (including the
    # `.clone()` each property getter itself does) produces another inference tensor,
    # regardless of whether no_grad/inference_mode is active at the call site. The
    # write_*_to_sim() methods do in-place writes (e.g. `self._data.root_link_pose_w[ids] =
    # ...`) straight into whatever a getter returns, which crashes ("Inplace update to
    # inference tensor...") the first time it's called on a buffer that's never been
    # de-tainted.
    #
    # In the old code (reset_to() only ever called after ~1000 steps of normal env.step()),
    # every such buffer happened to get flushed to a non-inference tensor by some other
    # incidental read first. Forcing the very first reset to fire immediately (below) can hit
    # a write_*_to_sim() call before that's happened, so de-taint every TimestampedBuffer here
    # explicitly: read each property once to trigger its lazy refetch, then replace the
    # underlying buffer with a fresh copy into a definitely-normal `torch.empty_like`
    # destination (`.clone()` alone would stay inference-tagged). This breaks the inference
    # lineage once and for all, since TimestampedBuffer.data is then this new plain tensor for
    # the rest of the run.
    def _detaint_asset_buffers(asset):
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

    with torch.no_grad():
        _detaint_asset_buffers(env.scene["robot"])
        _detaint_asset_buffers(env.scene["aff_object"])

    # Sample 10000 candidate goal points inside the union of the object's cooked
    # collision (convex-decomposition) pieces, in the object's local frame. These
    # get transformed by the object's world pose at reset time to pick IK goals.
    NUM_INTERIOR_GOALS = 10000
    object_prim_path = f"{env.scene.env_ns}/env_0/Object"
    convex_pieces = get_cooked_convex_pieces_local(object_prim_path, usd_path=args_cli.usd_path)
    interior_goal_points_local = sample_points_inside_convex_pieces(
        convex_pieces, NUM_INTERIOR_GOALS, env.device
    )
    print(f"[INFO] Sampled {interior_goal_points_local.shape[0]} interior goal points from "
          f"{len(convex_pieces)} cooked convex pieces.")

    # Bucket each interior point into one of 8 horizontal (azimuthal) octants around the
    # object's local-frame centroid, so at reset time we can restrict goal sampling to
    # whichever octant faces the robot's pelvis (i.e. the near side), instead of the whole
    # object.
    NUM_WEDGES = 8
    WEDGE_WIDTH = 2 * math.pi / NUM_WEDGES
    obj_centroid_local = interior_goal_points_local.mean(dim=0)  # (3,), xy used for angle
    rel = interior_goal_points_local[:, :2] - obj_centroid_local[:2]
    point_angles = torch.atan2(rel[:, 1], rel[:, 0])  # (-pi, pi]
    point_wedge = torch.remainder(point_angles, 2 * math.pi).div(WEDGE_WIDTH).floor().long()
    point_wedge = point_wedge.clamp(0, NUM_WEDGES - 1)
    # Per-wedge index lists (padded to the largest wedge's point count with -1, so we can
    # gather with a single randint call at reset time instead of a python loop).
    wedge_indices = [torch.nonzero(point_wedge == w, as_tuple=True)[0] for w in range(NUM_WEDGES)]
    max_wedge_size = max(w.numel() for w in wedge_indices)
    WEDGE_POOL = torch.full((NUM_WEDGES, max_wedge_size), -1, dtype=torch.long, device=env.device)
    wedge_sizes = torch.zeros(NUM_WEDGES, dtype=torch.long, device=env.device)
    for w, idxs in enumerate(wedge_indices):
        WEDGE_POOL[w, :idxs.numel()] = idxs
        wedge_sizes[w] = idxs.numel()
    print(f"[INFO] Octant point counts: {wedge_sizes.tolist()}")

    dt = env.step_dt
    timestep = 0
    max_steps = 100000

    # Leg links that should not register contacts during the IK (hands-only) phase. The legs
    # stay fully simulated the whole time (bent default pose, pelvis pinned) — only CONTACT
    # LOGGING ignores them while phase == "ik", via ContactLogger.set_sensors_enabled() below.
    #
    # Two earlier attempts at actually disabling physics/collision on the leg links failed:
    #   1. isaaclab.sim.schemas.modify_collision_properties() only writes a USD attribute; on
    #      the GPU PhysX pipeline collision shapes are parsed into the broadphase once at sim
    #      start and are NOT re-synced from USD live, so calling it after env creation is a
    #      silent no-op.
    #   2. The low-level tensor API's RigidBodyView.set_disable_simulations() is documented to
    #      work on articulation links, but in practice PhysX rejected it at runtime with
    #      "PxActor::setActorFlag: PxActorFlag::eDISABLE_SIMULATION is only supported by
    #      PxRigidDynamic and PxRigidStatic objects" — articulation links are neither, so this
    #      was a no-op too (with a warning spammed every call).
    # Filtering contact logging itself (rather than fighting PhysX) sidesteps both problems.
    leg_link_names = [
        "left_hip_yaw_link", "left_hip_roll_link", "left_hip_pitch_link", "left_knee_link", "left_ankle_link",
        "right_hip_yaw_link", "right_hip_roll_link", "right_hip_pitch_link", "right_knee_link", "right_ankle_link",
    ]

    # Leg joints are pinned in place during the IK phase the same way the pelvis root is: snapshot
    # each env's joint positions right after reset, then re-write that snapshot (with zero velocity)
    # into the physics buffer every step via write_joint_state_to_sim(). This bypasses the PD drives
    # entirely, so gravity/contact reaction forces can't make the legs drift or swing back into the
    # object — unlike relying on stiffness alone. Re-enabled (stopped) once WALK phase takes over.
    leg_joint_names = [
        "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
        "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
    ]

    # Set up robot arm/leg IK
    tensor_args = TensorDeviceType(device=env.device)

    # --- Setup for cycling solvers ---
    # IK phase only ever reaches with the hands/arms ("lh"/"rh" -> ee_link = virtual_hand_link).
    # "la"/"ra" (ee_link = ankle_link) are the LEG IK solvers from play_H1.py and are
    # intentionally excluded here: leg contact is handled entirely by the WALK phase's
    # locomotion policy. During the IK phase the legs simply stay at their default bent
    # (human-like standing) pose from H1_ContactsamplerEnvCfg.init_state.
    ik_types = ["lh", "rh"]
    current_solver_idx = 0  # global counter to cycle every reset, same as play_H1.py

    # cuRobo's IKSolver captures a CUDA graph on its FIRST solve_batch() call (use_cuda_graph=True
    # above) and then FORBIDS changing the batch size (number of IK problems) for the rest of the
    # run. The old code passed one row per env, locking the graph to env.num_envs and paying a full
    # num_envs-wide IK solve on every reset step — even though only ~5-10 envs actually reset per
    # step. Instead we pin the IK batch to a fixed IK_BATCH_SIZE: every solve_batch() call passes
    # exactly this many rows. Each reset step we pack the goals of up to IK_BATCH_SIZE resetting envs
    # into slots [0, num_ik) low-to-high (the rest of the fixed buffer holds a dummy reachable pose),
    # solve once, then scatter the solutions back to their env ids. With num_envs=4096 this drops the
    # per-step IK cost from a 4096-wide solve to a 256-wide one. reset_to() below still resets ALL
    # flagged envs (contact-driven resets are one-shot and must not be dropped) — only the IK solve
    # is capped. In the (practically impossible, given the desynced timeouts) event that more than
    # IK_BATCH_SIZE envs reset in a single step, the overflow envs respawn but get no fresh IK this
    # step; they simply time out and retry on a later step.
    IK_BATCH_SIZE = 256

    limbs_idx_to_ignore = []
    ee_link_names = ["left_elbow_link", "right_elbow_link"]
    limb_failures = torch.zeros(len(ik_types), device=env.device)
    limb_attempts = torch.zeros(len(ik_types), device=env.device)
    h1_solvers = {}
    limb_mappings = {}

    MIN_EVAL_ATTEMPTS = 200

    action_manager = env.action_manager
    body_joint_action_term = action_manager.get_term("body_joints")
    action_joint_names = body_joint_action_term._joint_names

    for r_type in ik_types:
        print(f"[INFO] Setting up IK solver for limb: {r_type}")
        yaml_name = f"unitree_h1_{r_type}.yml"
        config_path = join_path(get_robot_configs_path(), yaml_name)
        print(f"[INFO] Loading robot config from: {config_path}")
        config_file = load_yaml(config_path)
        urdf_file = config_file["robot_cfg"]["kinematics"]["urdf_path"]
        base_link = config_file["robot_cfg"]["kinematics"]["base_link"]
        ee_link = config_file["robot_cfg"]["kinematics"]["ee_link"]

        robot_cfg = RobotConfig.from_basic(urdf_file, base_link, ee_link, tensor_args)

        ik_config = IKSolverConfig.load_from_robot_config(
            robot_cfg,
            None,
            rotation_threshold=0.05,
            position_threshold=0.005,
            num_seeds=15,
            tensor_args=tensor_args,
            use_cuda_graph=True)
        h1_solvers[r_type] = IKSolver(ik_config)

        position_only_metric = PoseCostMetric(
            reach_partial_pose=True,
            reach_vec_weight=torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.4], device=env.device)
        )
        h1_solvers[r_type].update_pose_cost_metric(position_only_metric)

        curobo_names = robot_cfg.kinematics.cspace.joint_names
        limb_mappings[r_type] = [action_joint_names.index(name) for name in curobo_names]
        print(f"[INFO] Mapped cuRobo joints {curobo_names} to action indices {limb_mappings[r_type]} for limb {r_type}")

    print(f"[INFO] Initialized {len(ik_types)} IK solvers: {ik_types} + 1 walking policy")

    # --- Load the pre-trained walking policy (RSL-RL exported JIT actor) ---
    print(f"[INFO] Loading walking policy from: {args_cli.walk_policy_path}")
    walk_policy = torch.jit.load(args_cli.walk_policy_path, map_location=env.device)
    walk_policy.eval()

    # The walking policy's action term ("legs") is JointPositionAction over ALL 19 joints,
    # regex-resolved (`joint_names=[".*"]`, preserve_order=False) in the H1VelObject training
    # env, i.e. articulation order. This action buffer's "body_joints" term instead uses a
    # fixed, explicit joint list (preserve_order=True). Map by NAME, not position, so the
    # 19-dim policy output lands on the correct action indices regardless of ordering.
    robot_joint_names = env.scene["robot"].data.joint_names
    walk_action_indices = [action_joint_names.index(name) for name in robot_joint_names]
    print(f"[INFO] Mapped walking-policy joints {robot_joint_names} to action indices {walk_action_indices}")

    # Default joint positions, used to convert the policy's action offsets (scale=0.5,
    # use_default_offset=True during training) into the ContactSampler action buffer, which is
    # use_default_offset=False (raw joint targets), and by joint_pos_rel/joint_vel_rel obs terms.
    default_joint_pos_articulation_order = env.scene["robot"].data.default_joint_pos[:, :].clone()
    # default_joint_pos is already in articulation order (same order as robot_joint_names).

    walk_last_actions = torch.zeros((env.num_envs, len(robot_joint_names)), device=env.device)

    # Articulation-order indices for the leg joints, used to pin them in place during the IK
    # phase via write_joint_state_to_sim (see pinned_leg_joint_pos below).
    leg_joint_indices = [robot_joint_names.index(name) for name in leg_joint_names]

    # Which IK limb type (index into ik_types) each env is currently reaching with. Only
    # meaningful/updated during the "ik" phase.
    env_limb_indices = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    # Global phase, shared by ALL envs: "walk" (pre-trained locomotion policy, free-floating
    # base) first, then "ik" (arm/leg cuRobo IK, cycling la/ra/lh/rh, pelvis held fixed every
    # step). Walking always works regardless of object shape, so it runs first to guarantee
    # leg/foot contacts before spending budget on arm reaching (which not every object allows).
    # The scene has a single shared ArticulationCfg, so the pelvis can't be spawned fixed for
    # one phase and free for the other at the USD level (fix_root_link is a spawn-time property,
    # not something that can be toggled live). Instead the base is spawned free from the start,
    # and once the phase flips to "ik" every env's root pose is pinned back to its post-reset
    # value (with zero root velocity) every step below, mimicking a fixed-root base for the rest
    # of the run.
    phase = "walk"
    switch_at_contacts = int(round(args_cli.leg_switch_pct / 100.0 * args_cli.contacts_to_generate))
    pinned_root_pose = torch.zeros((env.num_envs, 7), device=env.device)
    pinned_leg_joint_pos = torch.zeros((env.num_envs, len(leg_joint_indices)), device=env.device)
    zero_leg_joint_vel = torch.zeros((env.num_envs, len(leg_joint_indices)), device=env.device)

    print(f"[INFO] Simulation started, will run until {args_cli.contacts_to_generate} contacts are generated or {max_steps} steps")
    num_dof = len(env.scene["robot"].data.joint_names)
    actions = torch.zeros((env.num_envs, num_dof), device=env.device)

    print("--- Isaac Lab Joint Names ---")
    for i, name in enumerate(joint_names):
        print(f"Index {i}: {name}")

    envs_to_reset = torch.zeros((env.num_envs, 1), device=env.device, dtype=torch.bool)

    with torch.inference_mode():
        root_pos = env.scene["robot"].data.root_pos_w[0]
        link0_pos = env.scene["robot"].data.body_pos_w[0, 3]

    robot_asset = env.scene["robot"]
    body_names = robot_asset.data.body_names

    print("--- Isaac Lab Body/Link Indices ---")
    for i, name in enumerate(body_names):
        print(f"Index {i}: {name}")

    env_ticker = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    # Consecutive-step counter for how long each env has been "close to target" (see
    # PUSH_GRACE_STEPS below) -- gives a sustained push time to register contact before the
    # no-contact early-abort can fire.
    close_ticker = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    # ── Adaptive per-phase timeout ────────────────────────────────────────────
    # Instead of a fixed MAX_WALK_EPISODE_DURATION / MAX_EPISODE_DURATION, track the
    # running average env_ticker value at which envs actually get a *contact-triggered*
    # reset (i.e. a real touch, not a timeout or an IK early-abort) and cap the episode at
    # 1.5x that average. Each phase gets its own independent running average, since walk
    # and IK have very different "time to touch" distributions; the walk average is
    # meaningless once IK starts, so it's reset to empty right at the phase switch (see
    # `just_switched` below) and IK begins accumulating its own from scratch. Until a
    # phase has logged at least one real contact, its average is undefined, so the static
    # MAX_WALK_EPISODE_DURATION / MAX_EPISODE_DURATION constants act as the initial
    # fallback bound for that phase only.
    walk_contact_ticks_sum = 0.0
    walk_contact_ticks_count = 0
    ik_contact_ticks_sum = 0.0
    ik_contact_ticks_count = 0

    def _adaptive_max_ticks(phase_name: str) -> int:
        if phase_name == "walk":
            fallback_s, tick_sum, tick_count = MAX_WALK_EPISODE_DURATION, walk_contact_ticks_sum, walk_contact_ticks_count
        else:
            fallback_s, tick_sum, tick_count = MAX_EPISODE_DURATION, ik_contact_ticks_sum, ik_contact_ticks_count
        if tick_count == 0:
            return int(fallback_s / env.step_dt)
        return max(1, round(1.5 * tick_sum / tick_count))

    pelvis_idx = env.scene["robot"].data.body_names.index("pelvis")
    idx_ee_tensor = torch.tensor(
        [env.scene["robot"].data.body_names.index(name) for name in ee_link_names],
        device=env.device, dtype=torch.long,
    )

    robot_marker_cfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Robot_OBB",
        markers={
            "box": sim_utils.CuboidCfg(
                size=(1.0, 1.0, 1.0),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0), opacity=0.4),
            )
        }
    )
    robot_marker = VisualizationMarkers(robot_marker_cfg)

    obj_marker_cfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Object_OBB",
        markers={
            "box": sim_utils.CuboidCfg(
                size=(1.0, 1.0, 1.0),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0), opacity=0.4),
            )
        }
    )
    obj_marker = VisualizationMarkers(obj_marker_cfg)

    robot_scale = torch.tensor(
        [robot_obb["width"], robot_obb["height"], 0.02], device=env.device
    ).repeat(env.num_envs, 1)

    obj_scale = torch.tensor(
        [obj_obb["width"], obj_obb["height"], 0.02], device=env.device
    ).repeat(env.num_envs, 1)

    total_contacts = 0
    # GPU-resident running total, updated every step with no CPU sync. `total_contacts`
    # (the plain Python int used for the while-loop exit and phase-switch checks) is only
    # refreshed from this periodically (see the 1s timer block below), trading a bounded
    # staleness (at most ~1s / a few hundred steps) for not blocking on the GPU every step.
    total_contacts_gpu = torch.zeros((), dtype=torch.long, device=env.device)
    # env.step() must stay at decimation=4 / sim.dt=0.005 (0.02s/step, 50Hz) to match the
    # walking policy's trained control rate — but contact logging/termination doesn't need to
    # run that fast. step_decimation=10 samples the logger once every 10 env steps (0.2s),
    # matching AnymalC_contactsampler's own env-step rate (see play_Anymal.py's
    # ContactLogger(..., history_length=15) at its decimation=40/sim.dt=0.005 = 0.2s/step).
    # history_length is in *logged* steps, so history_length=10 here spans 10 * 0.2s = 2.0s,
    # same real-world window as Anymal's setup.
    # gather_mode starts "walk" and is flipped to "ik" at the phase switch below, so every
    # logged touch is stamped with which phase produced it (see ContactLogger.step()'s
    # touch_dict) — lets a downstream parser split walk (leg) contacts from IK (hand) ones.
    logger = mdp.ContactLogger(env, buffer_size=500, history_length=10, step_decimation=10, gather_mode="walk")

    # WALK phase runs first with every sensor (including legs) enabled by default. IK phase is
    # hands-only: legs are physically present (bent, pinned) but must not count as contacts, so
    # leg contact logging gets disabled once the phase switches over (see the phase-switch block
    # in the main loop below).

    target_marker_cfg = VisualizationMarkersCfg(
        prim_path="/Visuals/IK_Target",
        markers={
            "sphere": sim_utils.SphereCfg(
                radius=0.05,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0), opacity=0.8),
            )
        }
    )
    target_marker = VisualizationMarkers(target_marker_cfg)

    ee_marker_cfg = VisualizationMarkersCfg(
        prim_path="/Visuals/EE_Current_Pos",
        markers={
            "sphere": sim_utils.SphereCfg(
                radius=0.06,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 1.0, 0.0), opacity=0.8),
            )
        }
    )
    ee_marker = VisualizationMarkers(ee_marker_cfg)

    active_local_targets = torch.zeros((env.num_envs, 3), device=env.device)

    # Fixed forward-walking velocity command (vx, vy, wz) for WALK envs. The policy was
    # trained with vy=0 always and only ever needs to walk straight since the object always
    # spawns directly ahead, so wz is left at 0 too.
    walk_vel_cmd = torch.zeros((env.num_envs, 3), device=env.device)
    walk_vel_cmd[:, 0] = args_cli.walk_lin_vel_x

    if args_cli.dry_run:
        print("[DRY RUN] Exiting before starting the simulation loop.")
        env.close()
        return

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

    # ── Reset/IK sub-section wall-time profiling ─────────────────────────────
    # The reset+IK block dominates the loop, so drill into its individual steps.
    # torch.cuda.synchronize() around each sub-section so async CUDA work is
    # attributed to the section that actually launched it (the reset block fires
    # only on reset steps, not every step, so syncing here is cheap overall).
    # Set IKPO_PROFILE_SYNC=0 to disable the syncs.
    PROFILE_SYNC = os.environ.get("IKPO_PROFILE_SYNC", "1") == "1"
    section_time = {
        "spawn_poses": 0.0,   # generate_touching_poses (OBB math)
        "reset_to": 0.0,      # env.reset_to() writing the new state into sim
        "goal_sampling": 0.0, # wedge pick + interior-point transform + overshoot
        "ik_solve": 0.0,      # cuRobo solver.solve_batch + fk
        "markers": 0.0,       # update_markers visualization
        "misc": 0.0,          # everything else in the reset block
    }
    section_calls = {k: 0 for k in section_time}

    # ── Top-level per-iteration wall-time profiling ──────────────────────────
    # Separate from `section_time` above (which only drills INTO the reset block and
    # only ticks on reset steps). These buckets partition the whole while-loop body so
    # we can see where each *iteration's* time goes now that the reset/IK block is no
    # longer the sole cost. `reset_block` here is the entire BLOCK 1 as one bucket (its
    # internals are still broken out in section_time), the rest cover everything else in
    # the iteration. Summed, these should account for ~all of the loop wall time.
    # `reset_block` is NOT a separate bucket here — the reset block's total is already the
    # sum of the section_time sub-sections above (printed as reset_block_total). These cover
    # everything ELSE in the iteration, so loop_time + reset-block-sum ≈ full loop wall time.
    loop_time = {
        "logger_step": 0.0,   # logger.step() contact eval at the top of BLOCK 1
        "walk_inference": 0.0,# BLOCK 2 walk-policy forward + action build (walk phase only)
        "env_step": 0.0,      # env.step(actions) — the physics/render sim advance
        "pin": 0.0,           # IK-phase re-pin writes (root pose/vel + leg joints)
    }
    loop_calls = {k: 0 for k in loop_time}

    def _sync():
        if PROFILE_SYNC and torch.cuda.is_available():
            torch.cuda.synchronize()

    class _sect:
        """Context manager: accumulate elapsed wall time into section_time[name]."""
        def __init__(self, name):
            self.name = name
        def __enter__(self):
            _sync()
            self.t0 = time()
            return self
        def __exit__(self, *exc):
            _sync()
            section_time[self.name] += time() - self.t0
            section_calls[self.name] += 1

    class _lsect:
        """Like _sect, but accumulates into the top-level per-iteration loop_time dict."""
        def __init__(self, name):
            self.name = name
        def __enter__(self):
            _sync()
            self.t0 = time()
            return self
        def __exit__(self, *exc):
            _sync()
            loop_time[self.name] += time() - self.t0
            loop_calls[self.name] += 1

    # Tails this process's own Kit log for the GPU narrow-phase corruption PhysX emits when a
    # contact/patch buffer overflows ("Scene state is corrupted" / "fail to launch kernel").
    # PhysX keeps emitting garbage contacts on later steps once that fires, and parse_log.py
    # discards them anyway (PHYSX_ERROR_WINDOW_MS), so there is nothing to gain by running the
    # sim out to max_steps/contacts_to_generate past that point.
    corruption_watch = mdp.PhysxCorruptionWatch()

    try:
        with tqdm(total=args_cli.contacts_to_generate, desc="Gathering Contacts", unit="contact", maxinterval=10.0) as pbar:
            simsteps_timer_start = time()
            simsteps_timer_steps = 0

            while (simulation_app.is_running() and timestep < max_steps
                   and total_contacts < args_cli.contacts_to_generate and corruption_watch.ok()):
                with torch.no_grad():

                    # ── GLOBAL PHASE SWITCH: once enough contacts are gathered, every env
                    # flips from the walking policy to arm/hand IK for the rest of the run. ──
                    just_switched = False
                    if phase == "walk" and total_contacts >= switch_at_contacts:
                        phase = "ik"
                        just_switched = True
                        print(f"[INFO] Switching ALL envs from the walking policy to arm/hand IK at {total_contacts} contacts.")
                        # Legs are done being used (walking is over) — stop counting their
                        # contacts; only arm/hand contacts count for the rest of the run.
                        logger.set_sensors_enabled(leg_link_names, enabled=False)
                        # Stamp every touch logged from here on as coming from the IK phase
                        # (see the logger construction above for the "walk" starting value).
                        logger.gather_mode = "ik"
                        # Walk's "average ticks to contact" has no bearing on IK's adaptive
                        # timeout -- clear it so IK's own running average starts from scratch.
                        walk_contact_ticks_sum = 0.0
                        walk_contact_ticks_count = 0

                    # Not every object allows a reachable arm/hand contact. IK is the last phase
                    # (nothing left to fall back to), so once every limb type's failure rate has
                    # crossed the threshold below, stop here with whatever contacts were already
                    # gathered instead of burning the rest of the step budget on an object arms
                    # can't reach.
                    if phase == "ik" and len(limbs_idx_to_ignore) >= len(ik_types):
                        print(f"[WARNING] All arm/hand IK limb types failed repeatedly for this object; stopping early with {total_contacts} contacts.")
                        break

                    # ── BLOCK 1: RESET & INSTANT IK / WALK COMMAND ──────────────────
                    # (this script never sets spawn_guard_steps, so envs_to_reset == the logger's
                    # new envs_logged return here -- counting stays as it was)
                    with _lsect("logger_step"):
                        envs_to_reset, envs_with_all_nan, _ = logger.step()

                    # Stays on-GPU: no .item()/sync here. The tqdm bar and the Python-side
                    # total_contacts int only get refreshed periodically, see the 1s timer
                    # block below.
                    total_contacts_gpu += envs_to_reset.squeeze(-1).sum()

                    if envs_to_reset.any():
                        # `envs_to_reset` here is still the RAW contact-triggered mask from
                        # logger.step() -- before the just_switched/timestep==0 forced-reset
                        # overwrites and the early_abort/timeout ORs below get folded in --
                        # so this only ever counts real touches, feeding the adaptive timeout.
                        contact_ticks = env_ticker[envs_to_reset.squeeze(-1)]
                        if phase == "walk":
                            walk_contact_ticks_sum += contact_ticks.sum().item()
                            walk_contact_ticks_count += contact_ticks.numel()
                        else:
                            ik_contact_ticks_sum += contact_ticks.sum().item()
                            ik_contact_ticks_count += contact_ticks.numel()

                    if just_switched:
                        # Force every env to reset into the walk phase's spawn logic below.
                        # Not counted as logged contacts — these are forced resets, not touches.
                        envs_to_reset = torch.ones((env.num_envs, 1), device=env.device, dtype=torch.bool)

                    if timestep == 0:
                        # straight to the first real spawn.
                        envs_to_reset = torch.ones((env.num_envs, 1), device=env.device, dtype=torch.bool)

                    if phase == "ik":
                        # --- distance-to-target early-abort logic (unchanged from play_H1.py) ---
                        pelvis_pos_w = env.scene["robot"].data.body_pos_w[:, pelvis_idx]

                        link_idx_per_env = idx_ee_tensor[env_limb_indices.long()]
                        link_pos = env.scene["robot"].data.body_pos_w[torch.arange(env.num_envs, device=env.device), link_idx_per_env].clone()
                        link_rot = env.scene["robot"].data.body_quat_w[torch.arange(env.num_envs, device=env.device), link_idx_per_env].clone()

                        virtual_hand_offset = torch.tensor([0.2605, 0.0, -0.0185], device=env.device)
                        arm_mask = env_limb_indices

                        masked_rot = link_rot
                        batched_offset = virtual_hand_offset.expand(masked_rot.shape[0], -1)
                        link_pos += quat_apply(masked_rot, batched_offset)

                        flat_quats = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device).repeat(env.num_envs, 1)
                        ee_marker.visualize(
                            translations=link_pos,
                            orientations=flat_quats
                        )

                        link_pos_relative = link_pos - pelvis_pos_w
                        offset_to_target = link_pos_relative[:, 0:2] - active_local_targets[:, 0:2]
                        distance_to_target = torch.norm(offset_to_target, dim=1)

                        close_to_target = distance_to_target < 0.05
                        nan_mask = envs_with_all_nan.squeeze()

                        close_ticker[close_to_target] += 1
                        close_ticker[~close_to_target] = 0
                        PUSH_GRACE_STEPS = 0
                        early_abort_mask = (close_ticker > PUSH_GRACE_STEPS) & nan_mask

                        if early_abort_mask.any():
                            # print(f"[INFO] {early_abort_mask.sum().item()} envs early-aborted due to no contact after being close to target for {PUSH_GRACE_STEPS} steps.")
                            
                            early_abort_limb_indices = env_limb_indices[early_abort_mask]
                            limb_counts = torch.bincount(early_abort_limb_indices, minlength=len(ik_types))
                            limb_failures[limb_counts.bool()] += limb_counts[limb_counts.bool()]

                            limb_failure_percentages = torch.zeros_like(limb_failures, dtype=torch.float32)
                            valid_attempts = limb_attempts > 0
                            limb_failure_percentages[valid_attempts] = (
                                limb_failures[valid_attempts].float() / limb_attempts[valid_attempts].float() * 100.0)
            
                            # print(f"[INFO] Current percentage of early-abort failures per limb type: {limb_failure_percentages.tolist()}")
                            for i in range(len(ik_types)):
                                if i not in limbs_idx_to_ignore and limb_attempts[i] > MIN_EVAL_ATTEMPTS and limb_failures[i] / limb_attempts[i] > 0.95:
                                    limbs_idx_to_ignore.append(i)
                                    print(f"[WARNING] Adding limb index {i} to ignore list due to high failure rate ({limb_failures[i].item()}/{limb_attempts[i].item()} = {limb_failures[i].item()/limb_attempts[i].item():.2f})")
                                    print(f"[DEBUG] Current ignore list indices: {limbs_idx_to_ignore}")

                        envs_to_reset[early_abort_mask] = True
                        envs_to_reset[env_ticker > _adaptive_max_ticks("ik")] = True
                    else:
                        envs_to_reset[env_ticker > _adaptive_max_ticks("walk")] = True

                    # --- Inside the Simulation Loop ---
                    if envs_to_reset.any():
                        reset_ids = envs_to_reset.squeeze(-1).nonzero(as_tuple=True)[0]
                        num_resets = len(reset_ids)

                        if args_cli.DEBUG_MODE:
                            # Confirms resets keep recurring (not just the forced timestep==0
                            # one) -- if this only ever prints once, the timeout/contact
                            # triggers below aren't firing and the object pose you see is
                            # simply whatever the very first reset wrote, forever.
                            print(f"[DEBUG][reset trigger] t={timestep} phase={phase} "
                                  f"num_resets={num_resets} env_ticker[reset_ids][:5]={env_ticker[reset_ids][:5].tolist()}")

                        logger.reset_idx(reset_ids)

                        actions[reset_ids] = 0.0
                        walk_last_actions[reset_ids] = 0.0

                        default_root = env.scene["robot"].data.default_root_state[reset_ids].clone()
                        default_joints = env.scene["robot"].data.default_joint_pos[reset_ids].clone()

                        if phase == "walk":
                            # --- WALK phase: same OBB touching-pose math as the IK phase, but
                            # restricted to a forward cone (side="front") since the walking
                            # policy can only approach an object by walking roughly forward.
                            # Robot spawns set back along its forward axis so it has room to
                            # accelerate before reaching the object. ---
                            obj_reset_poses = generate_touching_poses(
                                env, robot_obb, obj_obb, num_resets,
                                limb="leg", side="front", front_half_angle=args_cli.walk_front_half_angle_deg * math.pi / 180.0,
                            ).to(env.device)

                            default_root[:, 0] -= args_cli.walk_spawn_setback

                            reset_state = {
                                "articulation": {
                                    "robot": {
                                        "root_pose":      default_root[:, 0:7],
                                        "root_velocity":  torch.zeros((num_resets, 6), device=env.device),
                                        "joint_position": default_joints,
                                        "joint_velocity": torch.zeros_like(default_joints),
                                    }
                                },
                                "rigid_object": {
                                    "aff_object": {
                                        "root_pose":     obj_reset_poses,
                                        "root_velocity": torch.zeros((num_resets, 6), device=env.device),
                                    }
                                },
                                "deformable_object": {},
                                "gripper": {}
                            }

                            env.reset_to(reset_state, env_ids=reset_ids, is_relative=True)

                            if args_cli.DEBUG_MODE:
                                # Read the object pose straight back from the sim right after
                                # the write, to distinguish "generate_touching_poses computed a
                                # fresh pose but the write didn't stick" from "it's genuinely
                                # not being randomized". Compares the FIRST reset env this step
                                # only, to keep the log readable.
                                dbg_id = reset_ids[0].item()
                                commanded_local = obj_reset_poses[0, 0:2]
                                actual_world = env.scene["aff_object"].data.root_pos_w[dbg_id, 0:2]
                                actual_local = actual_world - env.scene.env_origins[dbg_id, 0:2]
                                print(f"[DEBUG][walk reset] env={dbg_id} commanded_local_xy={commanded_local.tolist()} "
                                      f"sim_local_xy_after_write={actual_local.tolist()}")

                        else:
                            # --- IK phase: identical logic to play_H1.py — cycle to the next
                            # limb type once per reset batch, spawn via the hemisphere/side OBB
                            # touching-pose logic, arms spawn lower. ---
                            active_limb = ik_types[current_solver_idx]
                            solver = h1_solvers[active_limb]
                            indices = limb_mappings[active_limb]

                            if active_limb in ["lh", "la"]:
                                spawn_side = "left"
                            elif active_limb in ["rh", "ra"]:
                                spawn_side = "right"
                            else:
                                spawn_side = None

                            if active_limb in ["lh", "rh"]:
                                limb = "arm"  # legacy naming from the source script: widens the reach cone
                                default_root[:, 2] -= 0.4
                            else:
                                limb = "leg"

                            with _sect("spawn_poses"):
                                obj_reset_poses = generate_touching_poses(env, robot_obb, obj_obb, num_resets, limb=limb, side=spawn_side).to(env.device)

                            env_limb_indices[reset_ids] = current_solver_idx

                            reset_state = {
                                "articulation": {
                                    "robot": {
                                        "root_pose":      default_root[:, 0:7],
                                        "root_velocity":  torch.zeros((num_resets, 6), device=env.device),
                                        "joint_position": default_joints,
                                        "joint_velocity": torch.zeros_like(default_joints),
                                    }
                                },
                                "rigid_object": {
                                    "aff_object": {
                                        "root_pose":     obj_reset_poses,
                                        "root_velocity": torch.zeros((num_resets, 6), device=env.device),
                                    }
                                },
                                "deformable_object": {},
                                "gripper": {}
                            }

                            with _sect("reset_to"):
                                env.reset_to(reset_state, env_ids=reset_ids, is_relative=True)

                            if args_cli.DEBUG_MODE:
                                # See the matching comment in the WALK-phase branch above.
                                dbg_id = reset_ids[0].item()
                                commanded_local = obj_reset_poses[0, 0:2]
                                actual_world = env.scene["aff_object"].data.root_pos_w[dbg_id, 0:2]
                                actual_local = actual_world - env.scene.env_origins[dbg_id, 0:2]
                                print(f"[DEBUG][ik reset] env={dbg_id} limb={active_limb} commanded_local_xy={commanded_local.tolist()} "
                                      f"sim_local_xy_after_write={actual_local.tolist()}")

                            # Snapshot the freshly-reset world-frame root pose so it can be
                            # re-applied every step below to keep the pelvis fixed in place.
                            pinned_root_pose[reset_ids] = env.scene["robot"].data.root_pose_w[reset_ids].clone()

                            # Snapshot the freshly-reset leg joint positions too, so they can be
                            # re-applied every step below to keep the feet/knees planted under the
                            # robot instead of drifting or swinging back to touch the object.
                            pinned_leg_joint_pos[reset_ids] = default_joints[:, leg_joint_indices]

                            # ── RUN IK IMMEDIATELY ──
                            # Pick a random interior point (in the object's local frame) per
                            # resetting env, then transform it into world space using the
                            # object's freshly-sampled reset pose (position + rotation). Object
                            # position is env-local (relative to env_origins per reset_to()'s
                            # is_relative=True semantics); orientation is already world-aligned.
                            #
                            # Restrict candidates to the octant (of 8, 45 deg each) facing the
                            # robot's pelvis: the object was placed at `placement_angle` from the
                            # robot (origin), so the direction from the object back to the robot
                            # is `placement_angle + pi`. Expressing that direction in the object's
                            # own (pre-rotation) local frame means subtracting the object's own
                            # rotation `theta`.
                            with _sect("goal_sampling"):
                                pelvis_pos_w = env.scene["robot"].data.body_pos_w[:, pelvis_idx]
                                env_origins = env.scene.env_origins[reset_ids]

                                placement_angle = torch.atan2(obj_reset_poses[:, 1], obj_reset_poses[:, 0])
                                theta = 2.0 * torch.atan2(obj_reset_poses[:, 6], obj_reset_poses[:, 3])  # qz, qw
                                facing_angle_local = placement_angle + math.pi - theta
                                facing_wedge = torch.remainder(facing_angle_local, 2 * math.pi).div(WEDGE_WIDTH).floor().long()
                                facing_wedge = facing_wedge.clamp(0, NUM_WEDGES - 1)

                                wedge_size = wedge_sizes[facing_wedge].clamp(min=1)  # avoid div/mod by 0
                                within_wedge_idx = (torch.rand(num_resets, device=env.device) * wedge_size).long()
                                interior_idx = WEDGE_POOL[facing_wedge, within_wedge_idx]
                                # Empty wedge (shouldn't happen with 10000 pts / 8 wedges, but guard anyway):
                                # fall back to a uniform-random point from the full pool.
                                empty_wedge = wedge_sizes[facing_wedge] == 0
                                if empty_wedge.any():
                                    interior_idx[empty_wedge] = torch.randint(
                                        0, interior_goal_points_local.shape[0], (int(empty_wedge.sum()),), device=env.device
                                    )
                                goal_points_local = interior_goal_points_local[interior_idx]
                                obj_reset_quat = obj_reset_poses[:, 3:7]
                                target_pos_w = obj_reset_poses[:, 0:3] + env_origins + quat_apply(obj_reset_quat, goal_points_local)

                                local_target_pos = target_pos_w - pelvis_pos_w[reset_ids]

                                # Push the commanded IK goal further past the interior point, along
                                # the pelvis->goal approach direction. The interior point itself is
                                # already unreachable (inside solid geometry), so cuRobo's best-effort
                                # solution already lands at/near the surface -- but a PD position
                                # controller's restoring force decays to ~0 once tracking error is
                                # small, so without this the hand just rests on the surface instead of
                                # actually pushing. Overshooting the *commanded* goal keeps a
                                # persistent position error (and therefore sustained push force)
                                # against the object for the whole hold, instead of the controller
                                # settling right at first contact.
                                PUSH_OVERSHOOT = 0.15  # meters, past the sampled interior point
                                approach_dir = torch.nn.functional.normalize(local_target_pos, dim=-1)
                                local_target_pos = local_target_pos + approach_dir * PUSH_OVERSHOOT

                                # Pack up to IK_BATCH_SIZE reset goals into a FIXED-size IK batch,
                                # filling slots [0, num_ik) low-to-high with the first num_ik reset
                                # envs' goals. The buffer is always exactly IK_BATCH_SIZE rows so the
                                # cuda-graph batch size never changes across solve_batch() calls; the
                                # unused tail slots keep a dummy reachable target (zeros -> quat
                                # identity, same as the old padding for non-reset envs) and their
                                # solutions are simply ignored. ik_reset_ids are the env ids that
                                # actually got IK this step (== reset_ids unless >256 reset at once).
                                num_ik = min(num_resets, IK_BATCH_SIZE)
                                ik_reset_ids = reset_ids[:num_ik]

                                batch_targets = torch.zeros((IK_BATCH_SIZE, 3), device=env.device)
                                batch_quats = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device).repeat(IK_BATCH_SIZE, 1)
                                batch_targets[:num_ik] = local_target_pos[:num_ik]

                                goal_poses = Pose(position=batch_targets, quaternion=batch_quats)

                            with _sect("ik_solve"):
                                with torch.enable_grad():
                                    ik_results = solver.solve_batch(goal_poses)
                                    new_local_targets = solver.fk(ik_results.solution.squeeze(1)).ee_position
                                    # Slots [0, num_ik) map back to ik_reset_ids low-to-high.
                                    active_local_targets[ik_reset_ids] = new_local_targets[:num_ik]

                            solutions = ik_results.solution.squeeze(1)
                            reset_solutions = solutions[:num_ik]
                            
                            # Count how many reset solutions are effectively all zeros
                            tol = 1e-3  # margin for rounding
                            zero_mask = torch.all(torch.abs(reset_solutions) < tol, dim=1)
                            # print(f"[DEBUG] IK phase: {zero_mask.sum().item()}/{num_ik} all-zero solutions (tol={tol}) for limb '{active_limb}' at timestep {timestep}")

                            valid_mask = ~torch.isnan(reset_solutions).any(dim=1)
                            # print(f"[DEBUG] IK phase: {valid_mask.sum().item()}/{num_ik} valid solutions for limb '{active_limb}' at timestep {timestep}")
                            # print(f"sample of valid solutions: {reset_solutions[valid_mask][:5]}")  # print first 5 valid solutions
                            if valid_mask.any():
                                final_reset_ids = ik_reset_ids[valid_mask]
                                limb_attempts[current_solver_idx] += len(final_reset_ids)
                                actions[final_reset_ids[:, None], indices] = reset_solutions[valid_mask]

                            # with _sect("markers"):
                            #     update_markers(env, obj_marker, robot_marker, target_marker, robot_scale, obj_scale, active_local_targets)

                            # Cycle to the next limb for the next time resets happen.
                            active = False
                            while active == False:
                                current_solver_idx = (current_solver_idx + 1) % len(ik_types)
                                if current_solver_idx not in limbs_idx_to_ignore:
                                    active = True

                        env_ticker[reset_ids] = 0
                        close_ticker[reset_ids] = 0
                        envs_to_reset[:] = False

                        if timestep == 0:
                            # All envs just reset together above, which would otherwise leave
                            # every env's MAX_EPISODE_DURATION timeout clock started on the exact
                            # same tick — timeout-driven resets (env_ticker > max_ticks below) then
                            # keep firing for many envs on the same step for the rest of the run,
                            # each paying the full IK-solve/reset_to cost in one pileup, alternating
                            # with stretches of cheap pure-stepping once nothing needs resetting
                            # (the "100/s, then standstill, then bursts" pattern). Give env_ticker a
                            # random head start so the *timeout* clock is desynchronized across envs
                            # from the very first step. (Envs that reset early via a real
                            # contact/early-abort already desync naturally over time; this only
                            # spreads out the timeout fallback so it doesn't start synchronized.
                            # Uses the current phase's adaptive bound (== the static fallback at
                            # this point, since no contact has happened yet to average).
                            max_ticks = _adaptive_max_ticks(phase)
                            env_ticker = torch.randint(
                                0, max_ticks, (env.num_envs,), device=env.device, dtype=torch.long
                            )

                    # ── BLOCK 2: WALKING POLICY INFERENCE (every step, WALK phase only) ──
                    if phase == "walk":
                        with _lsect("walk_inference"):
                            walk_obs = compute_walk_obs()
                            raw_actions = walk_policy(walk_obs)  # (N, 19), articulation joint order
                            walk_last_actions[:] = raw_actions

                            # Convert policy output (offset from default, scale=0.5) into raw
                            # joint-position targets, matching this env's use_default_offset=False
                            # JointPositionAction ("body_joints").
                            actions[:, walk_action_indices] = default_joint_pos_articulation_order + 0.5 * raw_actions

                    with _lsect("env_step"):
                        env.step(actions)

                    if phase == "ik":
                        with _lsect("pin"):
                            # Re-pin the root pose (and zero root velocity) every env so the pelvis
                            # stays fixed in place, since the articulation is spawned with a free
                            # root (required for the later walk phase) instead of fix_root_link=True.
                            env.scene["robot"].write_root_pose_to_sim(pinned_root_pose)
                            env.scene["robot"].write_root_velocity_to_sim(torch.zeros((env.num_envs, 6), device=env.device))

                            # Re-pin the leg joints the same way, so the feet/knees stay planted
                            # underneath the robot instead of drifting or swinging back to touch the
                            # object — direct joint-state writes bypass the PD drives entirely, so
                            # gravity/contact reaction forces can't move them.
                            env.scene["robot"].write_joint_state_to_sim(
                                pinned_leg_joint_pos, zero_leg_joint_vel, joint_ids=leg_joint_indices
                            )

                    env_ticker += 1
                    timestep += 1

                    simsteps_timer_steps += 1
                    simsteps_timer_elapsed = time() - simsteps_timer_start
                    if simsteps_timer_elapsed >= 1.0:
                        # Single sync/sec: pull the GPU-resident contact count to Python,
                        # update the progress bar and the total_contacts int used by the
                        # while-loop exit / phase-switch checks above.
                        new_total = total_contacts_gpu.item()
                        if new_total > total_contacts:
                            pbar.update(new_total - total_contacts)
                        total_contacts = new_total

                        if args_cli.DEBUG_MODE:
                            def _fmt_adaptive(name, tick_sum, tick_count):
                                if tick_count == 0:
                                    return f"{name}: no contacts yet (fallback max_ticks={_adaptive_max_ticks(name)})"
                                return (f"{name}: avg_ticks={tick_sum / tick_count:.1f} n={tick_count} "
                                        f"max_ticks={_adaptive_max_ticks(name)}")
                            print(f"[DEBUG][adaptive timeout] phase={phase} | "
                                  f"{_fmt_adaptive('walk', walk_contact_ticks_sum, walk_contact_ticks_count)} | "
                                  f"{_fmt_adaptive('ik', ik_contact_ticks_sum, ik_contact_ticks_count)}")

                        # Break down where the reset+IK block's wall time went over the last
                        # interval: per-call average (a "call" = one reset step) and each
                        # sub-section's share of the total reset-block time.
                        sub_order = ("spawn_poses", "reset_to", "goal_sampling", "ik_solve", "markers", "misc")
                        measured_ms = sum(section_time.values()) * 1e3
                        reset_calls = section_calls["ik_solve"] or section_calls["reset_to"]
                        parts = []
                        for name in sub_order:
                            tot_ms = section_time[name] * 1e3
                            calls = section_calls[name]
                            per_call_ms = tot_ms / calls if calls else 0.0
                            share = 100.0 * tot_ms / measured_ms if measured_ms else 0.0
                            parts.append(f"{name}={per_call_ms:.1f}ms ({share:.0f}%)")
                        # print(
                        #     f"[RESET/IK] phase={phase} {simsteps_timer_steps / simsteps_timer_elapsed:.1f} steps/s | "
                        #     f"reset_block_total={measured_ms / max(reset_calls, 1):.1f}ms/reset over {reset_calls} resets | "
                        #     + " ".join(parts),
                        #     flush=True,
                        # )

                        # Top-level per-iteration breakdown: where the whole loop's wall time
                        # went this interval. The reset block is folded back in as one bucket
                        # (its total = the section_time sum above), so these shares are of the
                        # total loop time. Any remainder up to 100% is unmeasured Python/tqdm
                        # overhead + this periodic reporting block itself.
                        interval_ms = simsteps_timer_elapsed * 1e3
                        loop_order = ("logger_step", "reset_block", "walk_inference", "env_step", "pin")
                        loop_totals_ms = dict(
                            reset_block=measured_ms,  # sum of the reset sub-sections
                            **{k: loop_time[k] * 1e3 for k in loop_time},
                        )
                        loop_call_counts = dict(
                            reset_block=reset_calls,
                            **{k: loop_calls[k] for k in loop_calls},
                        )
                        lparts = []
                        for name in loop_order:
                            tot_ms = loop_totals_ms[name]
                            calls = loop_call_counts[name]
                            per_call_ms = tot_ms / calls if calls else 0.0
                            share = 100.0 * tot_ms / interval_ms if interval_ms else 0.0
                            lparts.append(f"{name}={per_call_ms:.1f}ms/call ({share:.0f}%)")
                        measured_share = 100.0 * sum(loop_totals_ms.values()) / interval_ms if interval_ms else 0.0
                        # print(
                        #     f"[LOOP]     phase={phase} {simsteps_timer_steps / simsteps_timer_elapsed:.1f} steps/s | "
                        #     f"measured={measured_share:.0f}% of wall | "
                        #     + " ".join(lparts),
                        #     flush=True,
                        # )

                        # Reset per-interval accumulators.
                        for name in section_time:
                            section_time[name] = 0.0
                            section_calls[name] = 0
                        for name in loop_time:
                            loop_time[name] = 0.0
                            loop_calls[name] = 0

                        simsteps_timer_start = time()
                        simsteps_timer_steps = 0

    except KeyboardInterrupt:
        total_contacts = total_contacts_gpu.item()
        print(f"\n[INFO] Simulation interrupted early by user at {timestep * dt:.2f}s!")
        print(f"[INFO] Proceeding to parse {total_contacts} gathered contacts...")
    else:
        total_contacts = total_contacts_gpu.item()

    if corruption_watch.tripped:
        print(f"\n[ERROR] PhysX GPU narrow-phase corruption detected at {timestep * dt:.2f}s "
              f"(Scene state is corrupted / fail to launch kernel) -- stopping early with "
              f"{total_contacts} contacts gathered before it. Contacts near the error are "
              f"discarded at parse time regardless; this just stops wasting GPU time past it.")

    logger.flush()

    # 7. Close and Cleanup
    env.close()

    # 8. PARSE CONTACT LOG STUFF (Kept exactly as requested)
    print("[INFO] Simulation finished. Parsing logs...")
    log_dir = str(cfg["kit_log_dir"])
    try:
        # Ask Kit which log file THIS process is writing instead of scraping the shared log
        # dir for the newest file -- that scrape stole another run's log whenever two
        # simulations overlapped (see pipeline/contact_loop.py --num_workers).
        log_file_path = mdp.resolve_kit_log_file(log_dir)
        print(f"[INFO] Using log file: {log_file_path}")

        # Hand off to a background subprocess (see pipeline/contact_loop.py) instead of parsing
        # here, so the next simulation run can start without waiting on this log's parse.
        mdp.stage_log_for_background_parse(log_file_path, timestep, args_cli.num_envs)
    except Exception as e:
        print(f"[ERROR] Could not locate or process log file in {log_dir}: {e}")


if __name__ == "__main__":
    main()
    simulation_app.close()
