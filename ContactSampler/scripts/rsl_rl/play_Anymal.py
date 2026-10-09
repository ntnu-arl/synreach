# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
Play Anymal with OBB-based spawning: robot spawns at one side of the object,
goal is placed at the opposite side so the robot must cross the object.

Usage:
    python scripts/rsl_rl/play_Anymal.py \
        --resume --num_envs=64 --headless \
        --task=Isaac-AnymalC-ContactSampler-Play-v0 \
        --usd_path=/path/to/object.usd \
        --contacts_to_generate=5000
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
import cli_args  # isort: skip

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

parser = argparse.ArgumentParser(description="Play Anymal with OBB-based contact gathering.")
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default= 0)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--use_pretrained_checkpoint", action="store_true")
parser.add_argument("--usd_path", type=str, default=None)
parser.add_argument("--real-time", action="store_true", default=False)
parser.add_argument("--contacts_to_generate", type=int, default=1000)
parser.add_argument("--goal_lateral_frac", type=float, default=0.5,
                    help="Fraction in [0, 1] of the tangent cone (the angular range, "
                         "seen from the robot's spawn point, that touches the object "
                         "OBB padded by half the robot's footprint) used to offset the "
                         "goal direction away from straight-at-the-centre. 0 = legacy "
                         "straight-through-centre chord; 1 = goal sits right at the "
                         "grazing/tangent angle on a random side. Because the offset is "
                         "angular rather than a fixed distance, it scales correctly "
                         "regardless of how far the robot spawns from the object.")

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

if args_cli.video:
    args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import time
import torch
import gymnasium as gym

from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

from source.ContactSampler.ContactSampler.tasks.manager_based.contactsampler import mdp
from source.ContactSampler.ContactSampler.tasks.manager_based.contactsampler.mdp import stage_log_for_background_parse, resolve_kit_log_file


# ──────────────────────────────────────────────────────────────────────────────
# OBB helpers (shared logic with play_RF.py)
# ──────────────────────────────────────────────────────────────────────────────

def generate_touching_poses(env, obb_robot, obb_object, num_poses):
    """
    Returns (num_poses, 7) tensor [x, y, z, qw, qx, qy, qz].

    Each pose is the position/orientation of the OBJECT such that the two
    axis-aligned rectangles (robot at origin, object randomly rotated) are
    just touching.  Negate x/y to get the robot spawn position when the
    object is fixed at the origin.
    """
    w1 = float(obb_robot["width"])
    h1 = float(obb_robot["height"])

    max_distance = 0.8
    w1 += 2*np.random.uniform(0.0, max_distance)
    h1 += 2*np.random.uniform(0.0, max_distance)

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

    n1_x = torch.tensor([[1.0, 0.0, -1.0, 0.0]], device=env.device).expand(num_poses, -1)
    n1_y = torch.tensor([[0.0, 1.0, 0.0, -1.0]], device=env.device).expand(num_poses, -1)
    n2_x = torch.cat([c, -s, -c, s], dim=1)
    n2_y = torch.cat([s, c, -s, -c], dim=1)
    nx = torch.cat([n1_x, n2_x], dim=1)
    ny = torch.cat([n1_y, n2_y], dim=1)

    dot = rx * nx + ry * ny
    dot_safe = torch.where(dot > 1e-6, dot, torch.tensor(1.0, device=env.device))
    s1 = (w1 * torch.abs(nx) + h1 * torch.abs(ny)) / 2.0
    s2 = (w2 * torch.abs(nx * c + ny * s) + h2 * torch.abs(-nx * s + ny * c)) / 2.0
    d = s1 + s2
    raw_t = d / dot_safe
    t = torch.where(dot > 1e-6, raw_t, torch.tensor(float("inf"), device=env.device))
    min_t, _ = torch.min(t, dim=1)

    x = rx.squeeze(1) * min_t
    y = ry.squeeze(1) * min_t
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

# ──────────────────────────────────────────────────────────────────────────────
# OBB-based reset
# ──────────────────────────────────────────────────────────────────────────────

def _apply_obb_spawn(raw_env, reset_ids: torch.Tensor, obj_obb: dict, robot_obb: dict):
    """
    For each env in reset_ids:
      - Object: placed at centre (0,0) with random yaw
      - Robot:  placed at the OBB touch-point on one side  (-spawn_x, -spawn_y)
      - Goal:   set to the opposite touch-point            (+spawn_x, +spawn_y)

    The robot faces toward the object, so the goal is directly behind the
    object from the robot's perspective — it must cross to reach it.
    """
    num = len(reset_ids)
    device = raw_env.device

    # generate_touching_poses returns where the OBJECT would sit relative to
    # a robot at the origin.  We invert this: object stays at (0,0), robot
    # moves to (-spawn_x, -spawn_y).
    spawn_poses = generate_touching_poses(raw_env, robot_obb, obj_obb, num)
    spawn_xy = spawn_poses[:, :2]                        # [num, 2]

    # Direction from robot spawn toward object centre = normalised +spawn_xy
    yaw_to_obj = torch.atan2(spawn_xy[:, 1], spawn_xy[:, 0])

    # ── Robot state ──
    # Start from defaults so z-height, joint defaults, etc. are correct
    robot_state = raw_env.scene["robot"].data.default_root_state[reset_ids].clone()
    robot_state[:, 0] = -spawn_xy[:, 0]                  # x
    robot_state[:, 1] = -spawn_xy[:, 1]                  # y
    # robot_state[:, 2] preserved from defaults (Anymal C ≈ 0.5 m above ground)
    robot_state[:, 3] = torch.cos(yaw_to_obj / 2)        # qw
    robot_state[:, 4] = 0.0                               # qx
    robot_state[:, 5] = 0.0                               # qy
    robot_state[:, 6] = torch.sin(yaw_to_obj / 2)        # qz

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

    # ── Override pose_command: goal = opposite side of the object ──
    # Goal heading: robot at goal faces back toward its own spawn side.
    # Must write pos_command_w (world frame) + heading_command_w; the derived
    # pos_command_b is recomputed every step and would overwrite a direct write.
    #
    # Lateral goal offset (fix #2): instead of placing the goal at the exact
    # mirror touch-point (+spawn_xy) — which makes robot→goal a straight chord
    # radially through the object CENTRE, so the robot only ever strikes the
    # silhouette point — pick a goal DIRECTION off-centre so the path grazes the
    # object face instead of always crossing radially through the centre.
    #
    # Distance-robust version: a fixed lateral distance offset (the old approach)
    # corresponds to a smaller angular deviation the farther the robot spawns
    # from the object, and can overshoot past the object entirely when the robot
    # spawns close.  Instead we work in ANGLE space from the fixed spawn point:
    #   1. Pad the object OBB outward by half the robot's own footprint (so the
    #      tangent lines mark where the robot's BODY, not just its centre point,
    #      would just graze the object).
    #   2. Find the two tangent angles from the spawn point to that padded
    #      rectangle — the angular cone the object occludes.
    #   3. goal_lateral_frac interpolates the goal direction between "straight
    #      at the centre" (0) and "right at the tangent/grazing edge" (1) on a
    #      randomly chosen side, independently for each side since the cone is
    #      not generally symmetric about the centre direction.
    # This scales correctly with spawn distance because angular width — unlike
    # a fixed lateral offset — is exactly what shrinks/grows with distance the
    # same way object occlusion does.
    spawn_point = -spawn_xy  # robot's actual (x, y), object is at the origin
    lateral_frac = float(getattr(args_cli, "goal_lateral_frac", 0.0))
    if lateral_frac > 0.0:
        w2_half = float(obj_obb["width"]) / 2.0
        h2_half = float(obj_obb["height"]) / 2.0
        pad = 0.5 * float(robot_obb["height"])

        object_yaw = 2.0 * torch.atan2(spawn_poses[:, 6], spawn_poses[:, 3])  # qz, qw
        cos_t, sin_t = torch.cos(object_yaw), torch.sin(object_yaw)

        # The spawn point must stay OUTSIDE the padded rectangle for the tangent
        # angles below to be well-defined. generate_touching_poses only guarantees
        # clearance against the UNPADDED object OBB, so clamp pad per-env to the
        # margin actually available (spawn's distance past the unpadded edge, in
        # the object's local frame) rather than trusting the fixed 0.5*height pad
        # to always fit.
        spawn_local_x = cos_t * spawn_point[:, 0] + sin_t * spawn_point[:, 1]
        spawn_local_y = -sin_t * spawn_point[:, 0] + cos_t * spawn_point[:, 1]
        margin = torch.maximum(spawn_local_x.abs() - w2_half, spawn_local_y.abs() - h2_half)
        pad_eff = torch.clamp(margin - 0.01, min=0.0, max=pad)  # 1 cm safety margin

        hw = w2_half + pad_eff  # [num]
        hh = h2_half + pad_eff  # [num]
        corners_local_x = torch.stack([hw, hw, -hw, -hw], dim=1)   # [num, 4]
        corners_local_y = torch.stack([hh, -hh, hh, -hh], dim=1)   # [num, 4]
        corner_x = cos_t.unsqueeze(1) * corners_local_x - sin_t.unsqueeze(1) * corners_local_y
        corner_y = sin_t.unsqueeze(1) * corners_local_x + cos_t.unsqueeze(1) * corners_local_y

        rel_x = corner_x - spawn_point[:, 0:1]
        rel_y = corner_y - spawn_point[:, 1:2]
        corner_angle = torch.atan2(rel_y, rel_x)  # [num, 4]

        rel_angle = corner_angle - yaw_to_obj.unsqueeze(1)
        rel_angle = (rel_angle + math.pi) % (2.0 * math.pi) - math.pi  # wrap to (-pi, pi]
        cone_min = rel_angle.min(dim=1).values  # <= 0: left tangent offset
        cone_max = rel_angle.max(dim=1).values  # >= 0: right tangent offset

        t = torch.rand(num, device=device) * 2.0 - 1.0
        cone_mag = torch.where(t >= 0.0, cone_max, -cone_min)
        goal_angle = yaw_to_obj + t * lateral_frac * cone_mag
    else:
        goal_angle = yaw_to_obj

    goal_dist = 2.0 * torch.norm(spawn_xy, dim=1)  # same total path length as the legacy mirror-point goal
    goal_xy = spawn_point + goal_dist.unsqueeze(1) * torch.stack(
        [torch.cos(goal_angle), torch.sin(goal_angle)], dim=1
    )

    # Goal heading: fully random, INDEPENDENT of the approach direction / object
    # yaw / spawn side.  (Previously yaw_to_obj + pi, which tied the commanded
    # goal orientation to the approach axis.)  A uniform yaw in [-pi, pi) makes
    # the robot arrive at the goal facing an arbitrary direction.
    goal_heading = (torch.rand(num, device=device) * 2.0 - 1.0) * math.pi
    try:
        pose_cmd = raw_env.command_manager._terms["pose_command"]
        env_origins = raw_env.scene.env_origins[reset_ids]
        pose_cmd.pos_command_w[reset_ids, 0] = env_origins[:, 0] + goal_xy[:, 0]
        pose_cmd.pos_command_w[reset_ids, 1] = env_origins[:, 1] + goal_xy[:, 1]
        pose_cmd.pos_command_w[reset_ids, 2] = (
            env_origins[:, 2]
            + raw_env.scene["robot"].data.default_root_state[reset_ids, 2]
        )
        pose_cmd.heading_command_w[reset_ids] = goal_heading
    except Exception:
        pass

    # ── Clear per-episode contact tracking so stale flags don't cause
    #    spurious immediate re-termination at the start of the new episode ──
    if hasattr(raw_env, "contact_in_episode"):
        raw_env.contact_in_episode[reset_ids] = False


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.seed = random.seed()
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    log_root_path = os.path.join(current_script_dir, "..", "..", "logs", "rsl_rl", agent_cfg.experiment_name)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")

    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] No pre-trained checkpoint available for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)
    env_cfg.log_dir = log_dir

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
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # ── Policy ──
    print(f"[INFO] Loading model checkpoint from: {resume_path}")
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    try:
        policy_nn = runner.alg.policy
    except AttributeError:
        policy_nn = runner.alg.actor_critic

    normalizer = None
    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer

    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    raw_env = env.unwrapped
    dt = raw_env.step_dt

    # ── Contact logger (manual, same as play_RF / play_H1) ──
    # Drives the objsensor_* contact sensors every step, buffers contact logs,
    # and reports which envs registered a contact so we can OBB-respawn them.
    # history_length must be < episode length in steps (4s / 0.1s = 40) so a touch can
    # propagate to t0 before the episode times out. 5 steps = 0.5s history, matching
    # play_H1.py / play_RF.py, and leaves 35 steps of slack for touch timing.
    contact_logger = mdp.ContactLogger(raw_env, buffer_size=500, history_length=5)

    # ── Warm-up: one zero-action step to populate body positions ──
    obs = env.get_observations()
    with torch.no_grad():
        obs, _, _, _ = env.step(torch.zeros(env.num_envs, env.num_actions, device=raw_env.device))
    robot_obb = _compute_robot_obb(raw_env)

    # ── Initial OBB spawn for all envs ──
    all_ids = torch.arange(env.num_envs, device=raw_env.device)
    _apply_obb_spawn(raw_env, all_ids, obj_obb, robot_obb)

    total_contacts = 0
    CONTACT_THRESHOLD = args_cli.contacts_to_generate

    # Tails this process's own Kit log for the GPU narrow-phase corruption PhysX emits when a
    # contact/patch buffer overflows ("Scene state is corrupted" / "fail to launch kernel").
    # PhysX keeps emitting garbage contacts on later steps once that fires, and parse_log.py
    # discards them anyway (PHYSX_ERROR_WINDOW_MS), so there is nothing to gain by running the
    # sim out to CONTACT_THRESHOLD past that point.
    corruption_watch = mdp.PhysxCorruptionWatch()

    print(f"[INFO] Simulation started — will run until {CONTACT_THRESHOLD} contacts.")

    with tqdm(total=CONTACT_THRESHOLD, desc="Gathering Contacts", maxinterval=1.0) as pbar:
        while simulation_app.is_running() and total_contacts < CONTACT_THRESHOLD and corruption_watch.ok():
            start_time = time.time()

            with torch.inference_mode():
                # ── Evaluate contacts for THIS step ──
                # envs_to_reset[i] == True  → env i registered a contact and must be respawned
                # (this script never sets spawn_guard_steps, so envs_to_reset == the logger's new
                # envs_logged return here -- counting stays as it was, see ContactLogger.step())
                envs_to_reset, _, _ = contact_logger.step()

                contacts_this_step = int(envs_to_reset.sum().item())
                if contacts_this_step > 0:
                    total_contacts += contacts_this_step
                    pbar.update(contacts_this_step)

                # ── OBB re-spawn the envs that just made contact (also fold in any
                #    envs the env terminated on its own, e.g. time_out / no_contact) ──
                reset_mask = envs_to_reset.clone()

                actions = policy(obs)
                obs, _, done, _ = env.step(actions)

                reset_mask |= done.bool()
                if reset_mask.any():
                    ids = reset_mask.nonzero(as_tuple=True)[0]
                    _apply_obb_spawn(raw_env, ids, obj_obb, robot_obb)
                    contact_logger.reset_idx(ids)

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

    # Flush any contacts still sitting in the logger buffer
    contact_logger.flush()
    env.close()

    # ── Parse contact log ──
    log_dir = str(cfg["kit_log_dir"])
    try:
        # Ask Kit which log file THIS process is writing instead of scraping the shared log
        # dir for the newest file -- that scrape stole another run's log whenever two
        # simulations overlapped (see pipeline/contact_loop.py --num_workers).
        log_file_path = resolve_kit_log_file(log_dir)
        print(f"[INFO] Using log file: {log_file_path}")
        # Hand off to a background subprocess (see pipeline/contact_loop.py) instead of parsing
        # here, so the next simulation run can start without waiting on this log's parse.
        stage_log_for_background_parse(log_file_path, 0, args_cli.num_envs)
    except Exception as e:
        print(f"[ERROR] Could not locate log file in {log_dir}: {e}")
        raise


if __name__ == "__main__":
    main()
    simulation_app.close()
