# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(_p for _p in _pl.Path(__file__).resolve().parents if (_p / "project_config.json").exists())))
from synreach_config import cfg
import argparse
import sys
import torch
import os
from PIL import Image # Ensure 'Pillow' is installed
import numpy as np
from scipy.spatial import ConvexHull
from isaaclab.app import AppLauncher
import random
import math
from tqdm import tqdm



# from visualize_object import parse_contact_log  # isort: skip
# Option A (works when running as a script): add two levels up to sys.path, then import

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
)

# Option B (preferred if this module is inside a package and NOT executed as __main__):
# Use a relative import — three dots go up two packages
# from ...tasks.manager_based.anymalnavobject.mdp import parse_contact_log  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--bounding_radius", type=float, default=0.0, help="Bounding radius of the object for spawning purposes.")
parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")

parser.add_argument("--agent", type=str, default="env_cfg_entry_point", help="Name of the RL agent configuration entry point.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--use_pretrained_checkpoint", action="store_true", help="Use the pre-trained checkpoint from Nucleus.")
parser.add_argument("--usd_path", type=str, default=None, help="Path to the USD file for the object in the environment.")

parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--contacts_to_generate", type=int, default=10, help="Number of contacts to gather before terminating the simulation.")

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

# Load Franka robot config for IK and OBB calculations
config_file = load_yaml(join_path(get_robot_configs_path(), "franka.yml"))
urdf_file = config_file["robot_cfg"]["kinematics"][
    "urdf_path"
]  # Send global path starting with "/"
base_link = config_file["robot_cfg"]["kinematics"]["base_link"]
ee_link = config_file["robot_cfg"]["kinematics"]["ee_link"]
robot_cfg = RobotConfig.from_basic(urdf_file, base_link, ee_link, tensor_args)

from isaaclab.envs import ManagerBasedEnv
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from source.ContactSampler.ContactSampler.tasks.manager_based.contactsampler import mdp
# Ensure your task is registered so gym.make works, or import the config directly
# import ContactSampler.tasks  

def generate_touching_poses(env, obb_robot, obb_object, num_poses):
    """
    Calculates `num_poses` touching configurations between a fixed robot rectangle 
    and a randomly rotated object rectangle.
    
    :param obb_robot: Dict containing "width" and "height"
    :param obb_object: Dict containing "width", "height", and "angle_offset"
    :param num_poses: Integer number of poses to generate.
    :return: Torch tensor of shape (num_poses, 7) formatted as [x, y, z, qw, qx, qy, qz]
    """
    w1 = float(obb_robot["width"])
    h1 = float(obb_robot["height"])
    w2 = float(obb_object["width"])
    h2 = float(obb_object["height"])
    r2 = float(obb_object.get("angle_offset", 0.0))
    
    # 1. Generate random placement angles (restricted to the robot's +x half-plane,
    # i.e. [-pi/2, pi/2)) and object rotations (0 to 2*PI)
    placement_angles = (torch.rand(num_poses, device=env.device) - 0.5) * math.pi
    random_rotations = torch.rand(num_poses, device=env.device) * 2 * math.pi
    thetas = r2 + random_rotations
    
    # Ray directions from origin (unsqueezed to broadcast against 8 normals)
    rx = torch.cos(placement_angles).unsqueeze(1)
    ry = torch.sin(placement_angles).unsqueeze(1)
    
    # Precompute sin and cos for the rotated rectangle batch
    c = torch.cos(thetas).unsqueeze(1)
    s = torch.sin(thetas).unsqueeze(1)
    
    # 2. Build the 8 Minkowski boundary normals
    # Normals for R1 (fixed geometry, shape: num_poses x 4)
    n1_x = torch.tensor([[1.0, 0.0, -1.0, 0.0]], device=env.device).expand(num_poses, -1)
    n1_y = torch.tensor([[0.0, 1.0, 0.0, -1.0]], device=env.device).expand(num_poses, -1)
    
    # Normals for R2 (rotated geometry, shape: num_poses x 4)
    n2_x = torch.cat([c, -s, -c, s], dim=1)
    n2_y = torch.cat([s, c, -s, -c], dim=1)
    
    # Combine all 8 normals (shape: num_poses x 8)
    nx = torch.cat([n1_x, n2_x], dim=1)
    ny = torch.cat([n1_y, n2_y], dim=1)
    
    # 3. Ray-plane intersection math
    # Dot product of ray with each normal
    dot = rx * nx + ry * ny
    
    # Support functions (projected radius) for both rectangles
    s1 = (w1 * torch.abs(nx) + h1 * torch.abs(ny)) / 2.0
    s2 = (w2 * torch.abs(nx * c + ny * s) + h2 * torch.abs(-nx * s + ny * c)) / 2.0
    
    # Distance from origin to boundary planes
    d = s1 + s2
    
    # Prevent division by zero, calculate raw t
    dot_safe = torch.where(dot > 1e-6, dot, torch.tensor(1.0, device=env.device))
    raw_t = d / dot_safe
    
    # Where dot is invalid, set t to Infinity so torch.min ignores it
    t = torch.where(dot > 1e-6, raw_t, torch.tensor(float('inf'), device=env.device))
    
    # The innermost boundary intersection is the physical contact point
    min_t, _ = torch.min(t, dim=1)
    
    # 4. Construct the output Tensor (num_poses, 7)
    # Translation (x, y, z)
    x = rx.squeeze(1) * min_t
    y = ry.squeeze(1) * min_t
    z = torch.zeros(num_poses, device=env.device)
    
    # Rotation (Quaternion w, x, y, z representing rotation around Z-axis)
    qw = torch.cos(thetas / 2.0)
    qx = torch.zeros(num_poses, device=env.device)
    qy = torch.zeros(num_poses, device=env.device)
    qz = torch.sin(thetas / 2.0)
    
    # Stack into final (num_poses, 7) tensor
    return torch.stack([x, y, z, qw, qx, qy, qz], dim=1)

def sample_arm_positions_in_obb(obb_robot, num_poses, device, z_min=0.05, z_max=None):
    """Sample `num_poses` random EE positions within the robot OBB footprint.

    Positions are expressed in the arm (panda_link0) frame. The x,y are drawn
    uniformly across the robot OBB width/height (centered on the footprint), and
    z is drawn uniformly in (z_min, z_max] so the EE target is always above the
    robot (z > 0).

    :param obb_robot: dict with "width" and "height" (robot footprint, force_angle).
    :param num_poses: number of positions to generate.
    :param device: torch device.
    :param z_min: minimum height above the arm base (must be > 0).
    :param z_max: maximum height; defaults to max(width, height) of the footprint.
    :return: tensor of shape (num_poses, 3) of [x, y, z] in the arm frame.
    """
    w = float(obb_robot["width"])
    h = float(obb_robot["height"])
    if z_max is None:
        z_max = max(w, h)

    # x,y uniform within the footprint, centered on the robot OBB.
    x = (torch.rand(num_poses, device=device) - 0.5) * w
    y = (torch.rand(num_poses, device=device) - 0.5) * h
    # z strictly positive (above the robot) within [z_min, z_max].
    z = z_min + torch.rand(num_poses, device=device) * (z_max - z_min)
    return torch.stack([x, y, z], dim=1)


def get_usd_local_obb(usd_path: str, target_prim: str = None, margin: float = 0.01, plot: bool = True, force_angle: bool = False):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(usd_path)
    if not stage:
        print(f"Error: Could not open stage at {usd_path}")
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
                # 1. Get the local-to-world transform matrix
                xformable = UsdGeom.Xformable(prim)
                transform_matrix = np.array(xformable.ComputeLocalToWorldTransform(time_code))
                
                # 2. Convert raw points and multiply by transform matrix
                points_np = np.array(points)
                points_homo = np.column_stack((points_np, np.ones(len(points_np))))
                points_world_homo = points_homo @ transform_matrix
                
                # Prevent Double Scaling
                matrix_scale = np.linalg.norm(transform_matrix[0, :3])
                scale_factor = meters_per_unit
                if meters_per_unit < 1.0 and np.isclose(matrix_scale, meters_per_unit, atol=1e-3):
                    scale_factor = 1.0 
                
                points_world = points_world_homo[:, :3] * scale_factor
                all_points.append(points_world)
    
    if not all_points:
        return None
    
    pts = np.vstack(all_points)
    obj_height = np.max(pts, axis=0)[2] - np.min(pts, axis=0)[2]
    pts_2d = pts[:, :2] # Project to XY plane

    best_obb = {}

    if force_angle:
        angle = 0.0
        R = np.array([[1.0, 0.0], [0.0, 1.0]])
        b_min = np.min(pts_2d, axis=0)
        b_max = np.max(pts_2d, axis=0)
        
        # Centroid is the midpoint. Margin expands equally, so it doesn't shift the center.
        centroid = (b_min + b_max) / 2.0
        
        best_obb = {
            'centroid': centroid, # Returns an array: [x, y]
            'angle_offset': angle,
            'rotation_matrix': R,
            'width': (b_max[0] - b_min[0]) + 2 * margin,
            'height': (b_max[1] - b_min[1]) + 2 * margin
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
                
                # Calculate centroid in the rotated coordinate space
                c_rot = (b_min + b_max) / 2.0
                # Rotate the centroid back to the original world space
                centroid = c_rot @ R
                
                best_obb = {
                    'centroid': centroid, # Returns an array: [x, y]
                    'angle_offset': angle,
                    'rotation_matrix': R,
                    'width': (b_max[0] - b_min[0]) + 2 * margin,
                    'height': (b_max[1] - b_min[1]) + 2 * margin,
                    'object_height' : obj_height
                }
    print(f"Best OBB for {usd_path} - Centroid: {best_obb['centroid']}, Angle (deg): {np.degrees(best_obb['angle_offset'])}, Width: {best_obb['width']}, Height: {best_obb['height']}")
    # if plot and best_obb:
    #     filename = f"obb_visualization_{os.path.basename(usd_path).split('.')[0]}.png"
    #     _plot_obb(pts_2d, best_obb, filename=filename) 
            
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
    world_to_object = np.linalg.inv(object_to_world)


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
            if convex_idx == 0:
                      f"verts_object extent={verts_object.max(0)-verts_object.min(0)} "
                      f"verts_object centroid={verts_object.mean(0)}"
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
matplotlib.use('Agg') # Set backend to non-interactive before importing pyplot

def main():
    # 4. Environment Configuration
    # We grab the default config and override with CLI args
    from source.ContactSampler.ContactSampler.tasks.manager_based.contactsampler.ridgebackfranka_contactsampler_env_cfg import RF_ContactsamplerEnvCfg # Update this import path
    env_cfg = RF_ContactsamplerEnvCfg()
    
    MAX_EPISODE_DURATION = 6

    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device
    #Ensures new contacts are found evey time
    env_cfg.seed = random.randint(1,1000000)


    if args_cli.usd_path is not None:
        # 1. Create a temporary version of the USD without materials
        clean_usd_path = args_cli.usd_path # TEMPORARY HACK TO BYPASS MATERIAL STRIPPING, REVERT TO THE LINE ABOVE TO ENABLE IT
        # 2. Tell Isaac Lab to spawn the clean temporary version
        env_cfg.usd_path = clean_usd_path
        env_cfg.scene.aff_object.usd_path = clean_usd_path
        env_cfg.scene.aff_object.spawn.usd_path = clean_usd_path
        print(f"[INFO] Using Object USD: {clean_usd_path}")

    obj_obb = get_usd_local_obb(args_cli.usd_path)
    robot_obb = get_usd_local_obb(usd_path=str(cfg["robots_root"] / "Collected_ridgeback_franka/ridgeback_franka.usd"), target_prim="/panda_mobile/base_link", force_angle=True)


    print(f"obj_obb: {obj_obb}")
    print(f"robot_obb: {robot_obb}")

    # 5. Create Environment
    # Using the manager-based env directly skips the RL wrappers
    env = ManagerBasedEnv(cfg=env_cfg)

    # Warm-up step: PhysX only finishes cooking collision meshes (convex decomposition)
    # once the simulation has run at least one physics step. Use no_grad (not
    # inference_mode) since inference_mode permanently marprint(f"[DEBUG IK] {valid_mask.sum().item()}/{num_resets} object-target IK solves valid")ks persistent asset buffers
    # (e.g. joint_pos) as inference tensors, breaking later in-place writes from
    # env.reset_to() outside that context.
    with torch.no_grad():
        env.step(torch.zeros((env.num_envs, 10), device=env.device))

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

    # Bucket each interior point into one of 8 horizontal (azimuthal) wedges around the
    # object's local-frame centroid, so at reset time we can restrict goal sampling to
    # whichever wedge faces the arm (i.e. the near side), instead of the whole object.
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
    print(f"[INFO] Wedge point counts: {wedge_sizes.tolist()}")

    piece_bounds = np.array([p.bounds for p in convex_pieces])  # (num_pieces, 2, 3)
    piece_extents = piece_bounds[:, 1, :] - piece_bounds[:, 0, :]
    print(f"[DEBUG] Per-piece extent stats (units): min={piece_extents.min(axis=0)}, "
          f"max={piece_extents.max(axis=0)}, median={np.median(piece_extents, axis=0)}")

    # sim.dt=1/120, decimation=2 -> env.step()=1/60s; step_decimation=6 -> logger slot
    # spacing=0.1s; history_length=5 -> 0.5s history window (matches play_H1.py / play_Anymal.py).
    contact_logger = mdp.ContactLogger(env, buffer_size=1000, history_length=5, step_decimation=6)


    dt = env.physics_dt
    timestep = 0
    max_steps = 100000

    # Set up robot arm IK
    # Set up cuRobo GPU IK Solver
    tensor_args = TensorDeviceType(device=env.device)
    # (Assuming you load your robot_cfg YAML here)
    ik_config = IKSolverConfig.load_from_robot_config(
        robot_cfg,
        None, # No world config needed if you are just doing raw IK without collision avoidance
        rotation_threshold=0.05,
        position_threshold=0.005,
        num_seeds=10,
        tensor_args=tensor_args,
        use_cuda_graph=True
    )
    ik_solver = IKSolver(ik_config)

    # Create a metric that ignores orientation [rx, ry, rz] but tracks position [x, y, z]
    position_only_metric = PoseCostMetric(
        reach_partial_pose=True,
        reach_vec_weight=torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], device=env.device)
    )
    ik_solver.update_pose_cost_metric(position_only_metric)

    print(f"[INFO] Simulation started, will run until {args_cli.contacts_to_generate} contacts are generated or {max_steps} steps")
    actions = torch.zeros((env.num_envs, 10), device=env.device)

    # Print Isaac Lab Joint Names
    print("--- Isaac Lab Joint Names ---")
    joint_names = env.scene["robot"].data.joint_names
    for i, name in enumerate(joint_names):
        print(f"Index {i}: {name}")

    # cuRobo returns IK solutions ordered [panda_joint1 ... panda_joint7], but Isaac
    # Lab's joint_position tensor uses a different (interleaved) order — arm joints are
    # scattered among the base joints. Build the index map so we can scatter the 7 arm
    # angles into the correct joint_position columns when setting an initial pose.
    ARM_JOINT_ORDER = ["panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4",
                       "panda_joint5", "panda_joint6", "panda_joint7"]
    ARM_JOINT_IDX = torch.tensor(
        [joint_names.index(n) for n in ARM_JOINT_ORDER], device=env.device
    )
    print(f"[INFO] Arm joint indices (cuRobo->IsaacLab): {ARM_JOINT_IDX.tolist()}")
    print(f"[INFO] Arm joint names at those indices: {[joint_names[i] for i in ARM_JOINT_IDX.tolist()]}")


    envs_to_reset = torch.zeros((env.num_envs, 1), device=env.device, dtype=torch.bool)

    # 1. Access the articulation data
    robot_asset = env.scene["robot"]
    body_names = robot_asset.data.body_names

    # 2. Print all bodies with their indices
    print("--- Isaac Lab Body/Link Indices ---")
    for i, name in enumerate(body_names):
        print(f"Index {i}: {name}")

    # 3. Find the index for panda_link0 specifically. cuRobo's IK solver was built
    # from franka.yml with panda_link0 as the kinematic base, so all goal poses fed
    # to solve_batch() must be expressed in the panda_link0 frame, not world frame.
    # The mobile base can rotate/translate arbitrarily (it's a Ridgeback base), so
    # this frame is NOT a fixed offset from the articulation root -- it must be
    # read live from body_pos_w/body_quat_w at reset time.
    if "panda_link0" not in body_names:
        raise RuntimeError("panda_link0 not found in body names!")
    link0_index = body_names.index("panda_link0")
    print(f"\n[CONFIRMED] panda_link0 is at Index: {link0_index}")

    env_ticker = torch.zeros((env.num_envs,1))

    # Robot OBB Marker (Blue, semi-transparent)
    robot_marker_cfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Robot_OBB",
        markers={
            "box": sim_utils.CuboidCfg(
                size=(1.0, 1.0, 1.0), # Base size of 1m, we will scale it dynamically
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0), opacity=0.4),
            )
        }
    )
    robot_marker = VisualizationMarkers(robot_marker_cfg)

    # Object OBB Marker (Red, semi-transparent)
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

    # Pre-compute the scales based on your OBB dictionaries
    # We set Z-scale to 0.02m to make them "very thin cubes"
    robot_scale = torch.tensor(
        [robot_obb["width"], robot_obb["height"], 0.02], device=env.device
    ).repeat(env.num_envs, 1)
    
    obj_scale = torch.tensor(
        [obj_obb["width"], obj_obb["height"], 0.02], device=env.device
    ).repeat(env.num_envs, 1)

    # --- Precompute a pool of random initial arm joint configurations ---
    # Sample NUM_INIT_POSES random EE positions within the robot OBB footprint
    # (arm frame, z > 0), solve IK once before the sim starts, and save the
    # resulting arm joint positions. On reset we sample from this pool so the arm
    # starts from a varied pose; the object-target IK logic afterward is unchanged.
    #
    # NOTE: the IK solver uses a CUDA graph captured on its first solve_batch call,
    # which locks in the batch size. The in-loop object-target solve uses a full
    # env.num_envs batch, so we pad this precompute to env.num_envs as well to keep
    # the graph shapes consistent (otherwise: "changing goal type, cuda graph reset
    # not available"). We then keep the first NUM_INIT_POSES valid solutions.
    # Cap to env.num_envs since we solve a single padded batch of that size.
    NUM_INIT_POSES = min(100, env.num_envs)
    init_ee_positions = torch.zeros((env.num_envs, 3), device=env.device)
    init_ee_positions[:NUM_INIT_POSES] = sample_arm_positions_in_obb(robot_obb, NUM_INIT_POSES, env.device)
    init_ee_quats = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device).repeat(env.num_envs, 1)
    with torch.enable_grad():
        init_ik_results = ik_solver.solve_batch(Pose(position=init_ee_positions, quaternion=init_ee_quats))
    init_solutions = init_ik_results.solution.squeeze(1)[:NUM_INIT_POSES]  # (NUM_INIT_POSES, 7)
    # Keep only non-NaN solutions; fall back to zeros if none solved.
    init_valid_mask = ~torch.isnan(init_solutions).any(dim=1)
    ARM_JOINT_POOL = init_solutions[init_valid_mask]
    if ARM_JOINT_POOL.shape[0] == 0:
        print("[WARNING] No valid IK solutions for initial arm pool; falling back to zero pose.")
        ARM_JOINT_POOL = torch.zeros((1, init_solutions.shape[1]), device=env.device)
    print(f"[INFO] Precomputed {ARM_JOINT_POOL.shape[0]}/{NUM_INIT_POSES} valid initial arm poses.")

    last_nan_tensor = None
    total_contacts = 0

    # The arm is spawned directly at the random pooled joint config, so we drive it
    # straight to the object EE IK solution after reset (no intermediate phase).
    # pool_arm_target is retained as the spawned joint config and the NaN fallback for
    # the object IK; object_arm_target is the arm's sole action target.
    pool_arm_target = torch.zeros((env.num_envs, 7), device=env.device)   # spawn config / NaN fallback
    object_arm_target = torch.zeros((env.num_envs, 7), device=env.device) # arm action target
    
    # --- Before the loop ---
    # reset_count_history = []
    
    # Tails this process's own Kit log for the GPU narrow-phase corruption PhysX emits when a
    # contact/patch buffer overflows ("Scene state is corrupted" / "fail to launch kernel").
    # PhysX keeps emitting garbage contacts on later steps once that fires, and parse_log.py
    # discards them anyway (PHYSX_ERROR_WINDOW_MS), so there is nothing to gain by running the
    # sim out to max_steps/contacts_to_generate past that point.
    corruption_watch = mdp.PhysxCorruptionWatch()

    try:
        # 1. Track previous contacts for delta updates
        last_updated_contacts = 0

        # 2. Set total to the target number of contacts, and change the unit name
        with tqdm(total=args_cli.contacts_to_generate, desc="Gathering Contacts", unit="contact", maxinterval=10.0) as pbar:

            # 6. Simulation Loop
            while (simulation_app.is_running() and timestep < max_steps
                   and total_contacts < args_cli.contacts_to_generate and corruption_watch.ok()):
                with torch.no_grad():
                    
                    # ── BLOCK 1: RESET & INSTANT IK ──────────────────────────────────
                    # (this script never sets spawn_guard_steps, so envs_to_reset == the logger's
                    # new envs_logged return here -- counting stays as it was)
                    envs_to_reset, envs_with_all_nan, _ = contact_logger.step()
                    # print(envs_to_reset, envs_with_all_nan)
                    num_resets_this_step = envs_to_reset.squeeze().sum().item()
                    # reset_count_history.append(num_resets_this_step)
                    # if len(reset_count_history) > HISTORY_WINDOW:
                    #     reset_count_history.pop(0)

                    contacts_this_step = envs_to_reset.squeeze().sum().item()
                    total_contacts += contacts_this_step
                    if contacts_this_step > 0:
                        pbar.update(contacts_this_step)

                    envs_to_reset[env_ticker.flatten() > MAX_EPISODE_DURATION / env.physics_dt] = True

                    if envs_to_reset.any():
                        reset_ids = envs_to_reset.squeeze().nonzero(as_tuple=True)[0]
                        num_resets = len(reset_ids)
                        
                        # Zero out actions for resetting envs
                        actions[reset_ids] = torch.zeros(10, device=env.device)

                        default_root  = env.scene["robot"].data.default_root_state[reset_ids].clone()
                        default_joints = env.scene["robot"].data.default_joint_pos[reset_ids].clone()

                        # Base root pose: this [0.707,-0.707,0,0] / z=0.609 / x=0.3 is the
                        # robot's true upright rest pose (the rotated articulation root frame).
                        # default_root[:, 3:7] = torch.tensor([0.707, -0.707, 0.0, 0.0], device=env.device)
                        # default_root[:, 0]   = 0.3
                        # default_root[:, 2]   = 0.609206

                        obj_reset_poses = generate_touching_poses(env, robot_obb, obj_obb, num_resets).to(env.device)

                        # Spawn the arm at ZEROS (the configuration that keeps the base
                        # upright). The random pooled config is stored as the phase-1 action
                        # target so the arm drives there under PD control after spawn.
                        init_joints = torch.zeros_like(default_joints)
                        pool_idx = torch.randint(0, ARM_JOINT_POOL.shape[0], (num_resets,), device=env.device)
                        pool_arm_target[reset_ids] = ARM_JOINT_POOL[pool_idx]
                        init_joints[:, ARM_JOINT_IDX] = pool_arm_target[reset_ids]
                        reset_state = { 
                            "articulation": {
                                "robot": {
                                    "root_pose":      default_root[:, 0:7],
                                    "root_velocity":  torch.zeros((num_resets, 6), device=env.device),
                                    "joint_position": init_joints,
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
                        contact_logger.reset_idx(reset_ids)
                        # update_markers(env, obj_marker, robot_marker, robot_scale, obj_scale)

                        # ── RUN FIXED-BATCH IK IMMEDIATELY ──
                        # Pick a random interior point (in the object's local frame) per
                        # resetting env, then transform it into world space using the
                        # object's freshly-sampled reset pose (position + rotation). Object
                        # position is env-local (relative to env_origins per reset_to()'s
                        # is_relative=True semantics); orientation is already world-aligned.
                        #
                        # Restrict candidates to the wedge (of 8, 45 deg each) facing the arm:
                        # the object was placed at `placement_angle` from the robot (origin), so
                        # the direction from the object back to the robot is `placement_angle + pi`.
                        # Expressing that direction in the object's own (pre-rotation) local frame
                        # means subtracting the object's own rotation `theta`.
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
                        obj_reset_pos_w = obj_reset_poses[:, 0:3] + env.scene.env_origins[reset_ids]
                        obj_reset_quat = obj_reset_poses[:, 3:7]
                        goal_pos_w = obj_reset_pos_w + math_utils.quat_apply(obj_reset_quat, goal_points_local)

                        # cuRobo's IK solver was built from franka.yml with panda_link0 as the
                        # kinematic base, so goals must be expressed in the panda_link0 frame,
                        # not world frame. Read the live panda_link0 world pose right after
                        # reset_to() (which already called sim.forward() to update kinematics)
                        # so this is correct even though the mobile base is not axis-aligned
                        # with the world/env frame.
                        link0_pos_w = robot_asset.data.body_pos_w[reset_ids, link0_index]
                        link0_quat_w = robot_asset.data.body_quat_w[reset_ids, link0_index]
                        goal_pos_link0 = math_utils.quat_apply_inverse(
                            link0_quat_w, goal_pos_w - link0_pos_w
                        )
                        

                        # 1. Prepare a full-sized batch (env.num_envs) to keep CUDA graphs happy
                        full_batch_positions = torch.zeros((env.num_envs, 3), device=env.device)
                        full_batch_quats = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device).repeat(env.num_envs, 1)

                        # 2. Insert the actual targets for just the resetting envs
                        full_batch_positions[reset_ids] = goal_pos_link0

                        goal_poses = Pose(position=full_batch_positions, quaternion=full_batch_quats)

                        # 3. Solve for ALL environments at once (Synchronous)
                        with torch.enable_grad():
                            ik_results = ik_solver.solve_batch(goal_poses)

                        # 4. Extract ONLY the solutions for the resetting envs
                        solutions = ik_results.solution.squeeze(1)   # (num_envs, 7)
                        reset_solutions = solutions[reset_ids]
                        reset_success = ik_results.success.squeeze(-1)[reset_ids]

                        # cuRobo returns a "best effort" (non-NaN) joint solution even when
                        # it fails to converge to the goal -- it signals failure via `success`,
                        # not NaN. Ignoring `success` let unreached, often-degenerate best-effort
                        # solutions (e.g. curled toward the seed) through as if they were valid,
                        # which is why arms appeared to fold toward the origin after reset.
                        valid_mask = reset_success & ~torch.isnan(reset_solutions).any(dim=1)
                        

                        # Store the object-target IK as the phase-2 arm target. NaN solutions
                        # fall back to the pooled (phase-1) config so the arm just holds there.
                        new_object_target = pool_arm_target[reset_ids].clone()
                        if valid_mask.any():
                            new_object_target[valid_mask] = reset_solutions[valid_mask]
                        object_arm_target[reset_ids] = new_object_target

                        # Clean up ticker
                        env_ticker.masked_fill_(envs_to_reset.cpu().view(-1, 1), 0)
                        envs_to_reset[:] = False

                    # ── ARM TARGET ──────────────────────────────────────────────────
                    # The arm is spawned at the pooled config, so drive it straight to the
                    # object EE IK solution (falls back to the pooled config on NaN).
                    actions[:, :7] = object_arm_target

                    # Start moving the robot base towards the object if no contact after 3 s
                    base_actions_is_zero = torch.all(actions[:, 7:10] == 0, dim=1)

                    envs_to_move = (
                        envs_with_all_nan.squeeze() &
                        (env_ticker.flatten() > 3.0 / env.physics_dt).to(env.device) &
                        base_actions_is_zero
                    )

                    if envs_to_move.any():
                        env_indices = envs_to_move.nonzero(as_tuple=False).squeeze(-1)

                        # Direction to the object, expressed in the robot base frame (the
                        # base velocity action acts on body-frame prismatic x/y joints).
                        obj_pos_w    = env.scene["aff_object"].data.root_pos_w[env_indices]
                        robot_pos_w  = env.scene["robot"].data.root_pos_w[env_indices]
                        robot_quat_w = env.scene["robot"].data.root_quat_w[env_indices]

                        dir_w = obj_pos_w - robot_pos_w
                        dir_w[:, 2] = 0.0  # planar motion only
                        dir_b = math_utils.quat_apply_inverse(robot_quat_w, dir_w)

                        # Unit direction (xy) scaled to a fixed ~1.0 m/s approach speed; no yaw.
                        xy = dir_b[:, :2]
                        xy = xy / (torch.norm(xy, dim=1, keepdim=True) + 1e-6)
                        SPEED = 1.0
                        actions[env_indices, 7:9] = xy * SPEED
                        actions[env_indices, 9]   = 0.0  # no rotation

                    env.step(actions)

                    # Look at the actual velocity vs the commanded action
                    # actual_vel_x = env.scene["robot"].data.joint_vel[0, 7].item()
                    # actual_vel_y = env.scene["robot"].data.joint_vel[0, 8].item()
                    # print(f"Commanded: 0.5 | Actual Vel: X={actual_vel_x:.4f}, Y={actual_vel_y:.4f}")

                    env_ticker[:] += 1
                    timestep += 1


    except KeyboardInterrupt:
        print(f"\n[INFO] Simulation interrupted early by user at {timestep * dt:.2f}s!")
        print(f"[INFO] Proceeding to parse {total_contacts} gathered contacts...")

    if corruption_watch.tripped:
        print(f"\n[ERROR] PhysX GPU narrow-phase corruption detected at {timestep * dt:.2f}s "
              f"(Scene state is corrupted / fail to launch kernel) -- stopping early with "
              f"{total_contacts} contacts gathered before it. Contacts near the error are "
              f"discarded at parse time regardless; this just stops wasting GPU time past it.")

    # 7. Close and Cleanup
    contact_logger.flush()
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
