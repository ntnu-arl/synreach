# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Contact-sampling driver for the Clearpath Jackal, driving the wheels with RANDOM velocities
instead of the goal-directed pursuit controller in ``scripts/rl_games/play_Jackal.py`` (that
script's docstring explains the OBB/log-scraping machinery shared with this one).

Unlike the legged/arm robots' ``random_joint_vel/`` scripts, which drive every joint with an
independent random target, the Jackal's 4 wheel joints aren't independent: all four spin about
the same body axis (see ``jackal.py``), so per-joint-independent randomization would just be a
noisier way of doing the same differential-drive thing a wheel-PAIR randomization does. Instead,
this drives it the way a real skid-steer base's random-walk exploration would: the two wheels on
each SIDE are commanded together, one random velocity for the left side and an independent
random velocity for the right side -- so the base still drives/turns/spins coherently, just
toward no particular goal. No pursuit/heading controller, no brush-past aim logic: the robot
spawns close to the object and whatever the random left/right split happens to produce (forward,
backward, spinning on the spot, an arcing turn, ...) either walks it into the object or it
doesn't, and it gets a fresh split on the next reset.

Spawning: the robot's own OBB is the LOWER bound (the object is always placed at least touching
it, same as Anymal/RF's random_joint_vel scripts), and a flat +1 m radial gap on top of that is
the UPPER bound (``--spawn_gap``) -- unlike Anymal/RF/H1's kinematic reach envelopes, the Jackal
has no reach to bound by (it has to physically drive to the object, not extend a limb to it), so
the ceiling is just "the robot's own footprint, padded by up to a metre," isotropic in every
direction since a random L/R wheel split has no preferred heading either.

Usage:
    python ContactSampler/scripts/random_joint_vel/play_Jackal.py \
        --usd_path /path/to/object.usd --num_envs 64 --contacts_to_generate 500
"""

"""Launch Isaac Sim Simulator first."""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(_p for _p in _pl.Path(__file__).resolve().parents if (_p / "project_config.json").exists())))
from synreach_config import cfg
import argparse
import sys
import torch
import os
from PIL import Image  # Ensure 'Pillow' is installed
import numpy as np
from scipy.spatial import ConvexHull
from isaaclab.app import AppLauncher
import random
import math
from tqdm import tqdm

# Option A (works when running as a script): add two levels up to sys.path, then import
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
)
# scripts/ itself, so `import matte_capture` resolves to the side-car next door rather than to
# IsaacLab's own top-level `scripts` package, which is also on sys.path.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import matte_capture
import object_lookup

# Default subject for --record runs (the presentation/video object), used when no --usd_path
# is given. Data-gathering runs are unaffected: without --record the env cfg's own default
# object is still used.
RECORD_DEFAULT_USD = str(cfg["objects_root"] / "Assets/ArchVis/Commercial/Seating/Rave.usd")

# add argparse arguments
parser = argparse.ArgumentParser(description="Gather robot-object contacts with the Jackal base, driven by random left/right wheel velocities.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")

parser.add_argument("--agent", type=str, default="env_cfg_entry_point", help="Name of the RL agent configuration entry point.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--usd_path", type=str, default=None, help="Path to the USD file for the object in the environment. Optional -- defaults to Jackal_ContactsamplerEnvCfg's own USD_PATH_OBJECT (a DesPeres_Chair) if omitted.")
object_lookup.add_args(parser)

parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--contacts_to_generate", type=int, default=10, help="Number of contacts to gather before terminating the simulation.")
parser.add_argument(
    "--spawn_gap",
    type=float,
    default=1.0,
    help="Upper bound [m] on the extra radial clearance between the robot's and the object's "
         "OBBs at spawn, on top of them just touching (the lower bound, always 0). Each reset "
         "draws a fresh gap in [0, spawn_gap] per env, so the object lands anywhere from "
         "touching out to the robot's own OBB padded by this much -- 'robot_obb + spawn_gap'.",
)
parser.add_argument(
    "--wheel_vel_max",
    type=float,
    default=None,
    help="Upper bound [rad/s] on the per-side random wheel velocity (each reset draws left/right "
         "targets independently and uniformly from [-wheel_vel_max, wheel_vel_max]). Defaults to "
         "the wheel actuator's own velocity_limit_sim (see JACKAL_CFG in jackal.py) -- i.e. as "
         "fast as the drive can actually track -- so pass a smaller value for gentler contacts.",
)
parser.add_argument(
    "--max_object_distance",
    type=float,
    default=2.0,
    help="Reset an env early (without logging a contact, same as a time_out) once the robot's "
         "root drifts more than this far [m] from the object's root -- a random L/R wheel split "
         "has no controller steering it back, so without this an env that wanders off spends the "
         "rest of its episode driving through empty space instead of getting a fresh, nearby "
         "spawn sooner.",
)
parser.add_argument(
    "--env_spacing",
    type=float,
    default=None,
    help="Distance (m) between env origins in the cloned grid. Defaults to the env cfg's 3.0 m, "
         "which is fine for data gathering but puts the neighbouring envs' objects in shot when "
         "filming -- --record raises it to 30 m unless overridden here.",
)

matte_capture.add_args(parser)
# Real-time (RTX) rendering by default here; pass --cap_renderer pt for path-traced frames with alpha.
parser.set_defaults(cap_renderer="rt")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# --object NAME -> --usd_path, resolved before the app launches so a typo fails fast.
object_lookup.apply(args_cli)

# always enable cameras to record video
if args_cli.video or args_cli.record:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# Directory Kit drops its per-process log into. The contact data is scraped back out of that
# log at the end of the run (ContactLogger emits "CONTACTLOG:" lines through omni.log).
KIT_LOG_DIR = str(cfg["kit_log_dir"])

# Snapshot the log directory BEFORE the app launches, so afterwards we can tell which log is
# ours: it is the one that did not exist a moment ago. See scripts/rl_games/play_Jackal.py's
# docstring for why this matters (two contact-gathering jobs can run concurrently).
try:
    _PRE_EXISTING_LOGS = set(os.listdir(KIT_LOG_DIR))
except OSError:
    _PRE_EXISTING_LOGS = set()

# 2. Launch Simulator
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# 3. Isaac Lab / project imports
from isaaclab.envs import ManagerBasedEnv
from source.ContactSampler.ContactSampler.tasks.manager_based.contactsampler import mdp
from source.ContactSampler.ContactSampler.tasks.manager_based.contactsampler.jackal import (
    JACKAL_CFG,
    JACKAL_USD_PATH,
)

# All four wheel actuators share one velocity_limit_sim (see JACKAL_CFG) -- a single scalar, not
# a per-joint tensor, is all that's needed to clip the random targets.
WHEEL_VEL_LIMIT_SIM = JACKAL_CFG.actuators["wheels"].velocity_limit_sim


def generate_touching_poses(env, obb_robot, obb_object, num_poses, spawn_gap: float = 1.0):
    """
    Calculates `num_poses` placements of the OBJECT around a fixed robot rectangle at the
    origin, each pose's near surface anywhere from just touching the robot's OBB (spawn_gap=0
    for that pose) out to `spawn_gap` metres beyond it -- drawn fresh per pose so a reset batch
    doesn't all share one clearance.

    Same Minkowski-sum construction as scripts/rl_games/play_Jackal.py, but sampling the
    placement angle over the FULL circle (that script restricts to the robot's forward
    half-plane, since its controller always drives forward toward the object; this script's
    random L/R wheel split has no preferred heading, so there's no reason to bias placement to
    the front) and pushing outward by a per-pose random gap instead of a fixed --standoff.

    :param obb_robot: Dict containing "width" and "height"
    :param obb_object: Dict containing "width", "height", and "angle_offset"
    :param num_poses: Integer number of poses to generate.
    :param spawn_gap: Upper bound [m] on the extra clearance beyond touching.
    :return: Torch tensor of shape (num_poses, 7) formatted as [x, y, z, qw, qx, qy, qz]
    """
    w1 = float(obb_robot["width"])
    h1 = float(obb_robot["height"])
    w2 = float(obb_object["width"])
    h2 = float(obb_object["height"])
    r2 = float(obb_object.get("angle_offset", 0.0))

    # 1. Random placement angle (full circle -- no preferred approach heading) and object
    # rotation (0 to 2*PI).
    placement_angles = torch.rand(num_poses, device=env.device) * 2 * math.pi - math.pi
    random_rotations = torch.rand(num_poses, device=env.device) * 2 * math.pi
    thetas = r2 + random_rotations

    rx = torch.cos(placement_angles).unsqueeze(1)
    ry = torch.sin(placement_angles).unsqueeze(1)

    c = torch.cos(thetas).unsqueeze(1)
    s = torch.sin(thetas).unsqueeze(1)

    # 2. Build the 8 Minkowski boundary normals
    n1_x = torch.tensor([[1.0, 0.0, -1.0, 0.0]], device=env.device).expand(num_poses, -1)
    n1_y = torch.tensor([[0.0, 1.0, 0.0, -1.0]], device=env.device).expand(num_poses, -1)
    n2_x = torch.cat([c, -s, -c, s], dim=1)
    n2_y = torch.cat([s, c, -s, -c], dim=1)
    nx = torch.cat([n1_x, n2_x], dim=1)
    ny = torch.cat([n1_y, n2_y], dim=1)

    # 3. Ray-plane intersection math -- min_t is the touching distance (LOWER bound: the object's
    # near surface exactly on the robot OBB's boundary).
    dot = rx * nx + ry * ny
    s1 = (w1 * torch.abs(nx) + h1 * torch.abs(ny)) / 2.0
    s2 = (w2 * torch.abs(nx * c + ny * s) + h2 * torch.abs(-nx * s + ny * c)) / 2.0
    d = s1 + s2
    dot_safe = torch.where(dot > 1e-6, dot, torch.tensor(1.0, device=env.device))
    raw_t = d / dot_safe
    t = torch.where(dot > 1e-6, raw_t, torch.tensor(float('inf'), device=env.device))
    min_t, _ = torch.min(t, dim=1)

    # Push each pose out along its own ray by an independent random gap in [0, spawn_gap] --
    # the UPPER bound ("robot_obb + spawn_gap").
    gap = torch.rand(num_poses, device=env.device) * spawn_gap
    min_t = min_t + gap

    # 4. Construct the output Tensor (num_poses, 7)
    x = rx.squeeze(1) * min_t
    y = ry.squeeze(1) * min_t
    z = torch.zeros(num_poses, device=env.device)

    qw = torch.cos(thetas / 2.0)
    qx = torch.zeros(num_poses, device=env.device)
    qy = torch.zeros(num_poses, device=env.device)
    qz = torch.sin(thetas / 2.0)

    return torch.stack([x, y, z, qw, qx, qy, qz], dim=1)


def _resample_wheel_velocities(left_vel: torch.Tensor, right_vel: torch.Tensor, vel_max: float, reset_ids: torch.Tensor):
    """Draw a fresh, independent U[-vel_max, vel_max] target for each side (in-place), held
    constant for the whole episode -- same "resample only on reset, hold until the next one"
    convention scripts/random_joint_vel/play_Anymal.py uses for its per-joint targets."""
    num = len(reset_ids)
    unit = torch.rand(num, 2, device=left_vel.device) * 2.0 - 1.0  # U[-1, 1), columns = [left, right]
    left_vel[reset_ids] = unit[:, 0] * vel_max
    right_vel[reset_ids] = unit[:, 1] * vel_max


def get_usd_local_obb(usd_path: str, target_prim: str = None, margin: float = 0.01, force_angle: bool = False):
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
    pts_2d = pts[:, :2]  # Project to XY plane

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
            'object_height': obj_height,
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
                    'object_height': obj_height,
                }
    print(f"Best OBB for {usd_path} - Centroid: {best_obb['centroid']}, Angle (deg): {np.degrees(best_obb['angle_offset'])}, Width: {best_obb['width']}, Height: {best_obb['height']}")

    return best_obb


def main():
    # 4. Environment Configuration
    from source.ContactSampler.ContactSampler.tasks.manager_based.contactsampler.jackal_contactsampler_env_cfg import (
        Jackal_ContactsamplerEnvCfg,
    )
    env_cfg = Jackal_ContactsamplerEnvCfg()

    MAX_EPISODE_DURATION = 4.0

    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device
    # Ensures new contacts are found every time
    env_cfg.seed = random.randint(1, 1000000)

    # Filming needs the envs far enough apart that no neighbouring env's object (or robot)
    # drifts into shot. Spacing only moves the env origins; spawning is robot-local.
    if args_cli.env_spacing is not None:
        env_cfg.scene.env_spacing = args_cli.env_spacing
    elif args_cli.record:
        env_cfg.scene.env_spacing = 30.0
        print(f"[INFO] --record: env_spacing raised to {env_cfg.scene.env_spacing} m so neighbouring "
              f"envs stay out of frame (override with --env_spacing).")

    if args_cli.record and args_cli.usd_path is None:
        args_cli.usd_path = RECORD_DEFAULT_USD
        print(f"[INFO] --record: defaulting --usd_path to {args_cli.usd_path}")

    # --usd_path is optional: Jackal_ContactsamplerEnvCfg.__post_init__ already fills
    # env_cfg.usd_path in with a default object (USD_PATH_OBJECT in
    # jackal_contactsampler_env_cfg.py) when nothing else sets it, so an omitted --usd_path just
    # falls through to that -- same "CLI overrides, otherwise fall back to the env cfg's own
    # default" convention scripts/random_joint_vel/play_Anymal.py uses.
    if args_cli.usd_path is not None:
        clean_usd_path = args_cli.usd_path  # TEMPORARY HACK TO BYPASS MATERIAL STRIPPING
        env_cfg.usd_path = clean_usd_path
        env_cfg.scene.aff_object.usd_path = clean_usd_path
        env_cfg.scene.aff_object.spawn.usd_path = clean_usd_path
    print(f"[INFO] Using Object USD: {env_cfg.usd_path}")

    obj_obb = get_usd_local_obb(env_cfg.usd_path)
    # Restrict the robot OBB to /jackal/base_link -- same reasoning as scripts/rl_games/play_Jackal.py.
    robot_obb = get_usd_local_obb(usd_path=JACKAL_USD_PATH, target_prim="/jackal/base_link", force_angle=True)

    print(f"obj_obb: {obj_obb}")
    print(f"robot_obb: {robot_obb}")

    wheel_vel_max = args_cli.wheel_vel_max if args_cli.wheel_vel_max is not None else WHEEL_VEL_LIMIT_SIM
    print(f"[INFO] Random wheel velocity range: [-{wheel_vel_max:.2f}, {wheel_vel_max:.2f}] rad/s per side "
          f"(actuator limit: {WHEEL_VEL_LIMIT_SIM:.2f} rad/s)")

    # 5. Create Environment
    env = ManagerBasedEnv(cfg=env_cfg)

    num_actions = env.action_manager.total_action_dim
    print(f"[INFO] Action dim: {num_actions} (expected 4 wheel velocities)")

    # Warm-up step so PhysX has actually simulated once before the logger starts reading
    # contacts. no_grad (not inference_mode) for the same reason play_Jackal.py's does.
    with torch.no_grad():
        env.step(torch.zeros((env.num_envs, num_actions), device=env.device))

    # sim.dt=1/120, decimation=2 -> env.step()=1/60s; step_decimation=6 -> logger slot
    # spacing=0.1s; history_length=5 -> 0.5s history window (matches play_Jackal.py).
    #
    # spawn_guard_steps: unlike scripts/rl_games/play_Jackal.py (whose --standoff defaults to a
    # positive gap, so the robot never spawns already touching), this script's spawn_gap lower
    # bound is 0 -- a pose can spawn exactly touching. A guard is needed so a spawn-time touch
    # (never reached by any actual wheel motion) doesn't get logged as a real contact -- same
    # role scripts/random_joint_vel/play_RF.py's --spawn_guard_steps plays for its own
    # object-position-unconditioned arm poses. 12 steps covers the first two real
    # contact-logger reads at step_decimation=6 (the very first read is always dropped anyway
    # as stale post-teleport PhysX data -- see ContactLogger).
    #
    # gather_mode is tagged "random_joint_vel" (not e.g. "random_velocity") on purpose: it's the
    # same generic "not the goal-directed/policy script" pool tag every other robot's
    # random_joint_vel/ script uses, and pipeline/contact_loop.py's --random_joints plumbing
    # (gather_mode_for_robot(), _row_matches_mode()) filters/counts metadata.csv rows against
    # that exact string.
    contact_logger = mdp.ContactLogger(
        env, buffer_size=300, history_length=5, step_decimation=12,
        gather_mode="random_joint_vel", spawn_guard_steps=12,
    )

    step_dt = env.step_dt
    max_episode_steps = MAX_EPISODE_DURATION / step_dt

    timestep = 0
    max_steps = 100000

    print(f"[INFO] Simulation started, will run until {args_cli.contacts_to_generate} contacts are generated or {max_steps} steps")
    actions = torch.zeros((env.num_envs, num_actions), device=env.device)

    print("--- Isaac Lab Joint Names ---")
    joint_names = env.scene["robot"].data.joint_names
    for i, name in enumerate(joint_names):
        print(f"Index {i}: {name}")

    robot_asset = env.scene["robot"]
    body_names = robot_asset.data.body_names
    print("--- Isaac Lab Body/Link Indices ---")
    for i, name in enumerate(body_names):
        print(f"Index {i}: {name}")

    env_ticker = torch.zeros((env.num_envs, 1))

    # Per-env random per-side wheel velocity targets [rad/s]. Resampled on every reset, held
    # constant until the next one (see _resample_wheel_velocities).
    left_vel = torch.zeros(env.num_envs, device=env.device)
    right_vel = torch.zeros(env.num_envs, device=env.device)

    total_contacts = 0

    # ── Transparent-background capture rig (no-op without --record) ───────────
    # Matte ground + per-env cameras parked in each env's OBJECT frame. Apart from redrawing
    # spawns that would hide the robot behind the object, it leaves spawning, wheel commands,
    # contact logging and resets alone.
    capture = matte_capture.MatteCapture(env, args_cli, obj_obb, tag="jackal_random_joint_vel")

    # Initial spawn + random velocities for every env (first reset, outside the main loop's
    # contact-triggered reset path).
    all_ids = torch.arange(env.num_envs, device=env.device)
    with torch.no_grad():
        default_root = env.scene["robot"].data.default_root_state[all_ids].clone()
        default_joints = env.scene["robot"].data.default_joint_pos[all_ids].clone()
        obj_reset_poses = capture.sample_visible_spawns(
            lambda idx: generate_touching_poses(env, robot_obb, obj_obb, len(idx), spawn_gap=args_cli.spawn_gap),
            env.num_envs, default_root[:, :2],
        )
        reset_state = {
            "articulation": {
                "robot": {
                    "root_pose":      default_root[:, 0:7],
                    "root_velocity":  torch.zeros((env.num_envs, 6), device=env.device),
                    "joint_position": torch.zeros_like(default_joints),
                    "joint_velocity": torch.zeros_like(default_joints),
                }
            },
            "rigid_object": {
                "aff_object": {
                    "root_pose":     obj_reset_poses,
                    "root_velocity": torch.zeros((env.num_envs, 6), device=env.device),
                }
            },
            "deformable_object": {},
            "gripper": {}
        }
        env.reset_to(reset_state, env_ids=all_ids, is_relative=True)
        contact_logger.reset_idx(all_ids)
        _resample_wheel_velocities(left_vel, right_vel, wheel_vel_max, all_ids)

    # Objects are now at their first touching poses: frame them.
    capture.place_cameras()
    # Render settings get partially reset while the renderer initialises, so re-assert them
    # once the first frames have been pumped.
    capture.apply_render_settings()
    # Set once --max_frames worth of footage has been captured (never, without --record).
    capture_done = False

    # Tails this process's own Kit log for the GPU narrow-phase corruption PhysX emits when a
    # contact/patch buffer overflows ("Scene state is corrupted" / "fail to launch kernel").
    # PhysX keeps emitting garbage contacts on later steps once that fires, and parse_log.py
    # discards them anyway (PHYSX_ERROR_WINDOW_MS), so there is nothing to gain by running the
    # sim out to max_steps/contacts_to_generate past that point.
    corruption_watch = mdp.PhysxCorruptionWatch()

    try:
        with tqdm(total=args_cli.contacts_to_generate, desc="Gathering Contacts", unit="contact", maxinterval=10.0) as pbar:

            while (simulation_app.is_running() and timestep < max_steps
                   and total_contacts < args_cli.contacts_to_generate and corruption_watch.ok()
                   and not capture_done):
                with torch.no_grad():

                    # -- BLOCK 1: RESET --------------------------------------------
                    envs_to_reset, _, envs_logged = contact_logger.step()

                    # Which body parts the logged contacts were made with (only needed to sort the
                    # capture into per-part clips). Read NOW, before reset_idx() wipes the history.
                    contact_parts = matte_capture.contact_parts_from_logger(capture, contact_logger, envs_logged)

                    # Count envs_logged (an actual CONTACTLOG line written), NOT envs_to_reset:
                    # with spawn_guard_steps > 0 (this script's is 12 -- see contact_logger
                    # construction above), envs_to_reset also includes spawn-guard resets that
                    # were never logged, so summing it here would over-count and stop this run
                    # short of contacts_to_generate real entries -- same distinction
                    # play_RF.py's random_joint_vel script makes for the same reason.
                    contacts_this_step = envs_logged.squeeze().sum().item()
                    total_contacts += contacts_this_step
                    if contacts_this_step > 0:
                        pbar.update(contacts_this_step)

                    timed_out = (env_ticker.flatten() > max_episode_steps).to(env.device)
                    envs_to_reset[timed_out] = True

                    # Wandered-off guard: with a random L/R wheel split (no controller steering
                    # it back), the base can drift arbitrarily far from the object instead of
                    # ever bumping into it -- reset those envs early rather than burning the rest
                    # of the episode driving through empty space. Planar (XY) distance between
                    # the robot and object roots; not counted as a contact, same as a time_out.
                    robot_xy = env.scene["robot"].data.root_pos_w[:, :2]
                    obj_xy = env.scene["aff_object"].data.root_pos_w[:, :2]
                    dist_to_object = torch.linalg.norm(robot_xy - obj_xy, dim=1)
                    wandered_off = dist_to_object > args_cli.max_object_distance
                    envs_to_reset[wandered_off] = True

                    if envs_to_reset.any():
                        reset_ids = envs_to_reset.squeeze().nonzero(as_tuple=True)[0]
                        num_resets = len(reset_ids)

                        # File each ending episode's frames before the respawn: contact clips go to
                        # contacts/<body_part>/, the rest are dropped (or kept with --keep_no_contact).
                        if capture.enabled and capture.sort_by_contact:
                            reasons = {i: ("wandered_off" if bool(wandered_off[i]) else
                                           "timeout" if bool(timed_out[i]) else "spawn_guard")
                                       for i in reset_ids.tolist() if i not in contact_parts}
                            capture.end_episodes(reset_ids, contact_parts, reasons)

                        default_root = env.scene["robot"].data.default_root_state[reset_ids].clone()
                        default_joints = env.scene["robot"].data.default_joint_pos[reset_ids].clone()

                        obj_reset_poses = capture.sample_visible_spawns(
                            lambda idx: generate_touching_poses(
                                env, robot_obb, obj_obb, len(idx), spawn_gap=args_cli.spawn_gap
                            ),
                            num_resets, default_root[:, :2],
                        )

                        reset_state = {
                            "articulation": {
                                "robot": {
                                    "root_pose":      default_root[:, 0:7],
                                    "root_velocity":  torch.zeros((num_resets, 6), device=env.device),
                                    "joint_position": torch.zeros_like(default_joints),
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
                        _resample_wheel_velocities(left_vel, right_vel, wheel_vel_max, reset_ids)
                        # Object teleported: re-park those envs' cameras in its new frame.
                        capture.place_cameras(reset_ids)

                        env_ticker.masked_fill_(envs_to_reset.cpu().view(-1, 1), 0)
                        envs_to_reset[:] = False

                    # -- BLOCK 2: DRIVE WITH RANDOM LEFT/RIGHT WHEEL VELOCITIES ----
                    # Constant per-side command, matching ActionsCfg.base_velocity's
                    # preserve_order=True joint list [front_left, front_right, rear_left, rear_right]
                    # (see differential_drive_command() in scripts/rl_games/play_Jackal.py for the
                    # equivalent (v, omega)-based mapping this replaces).
                    actions[:, 0] = left_vel
                    actions[:, 1] = right_vel
                    actions[:, 2] = left_vel
                    actions[:, 3] = right_vel

                    env.step(actions)

                    env_ticker[:] += 1
                    timestep += 1

                    # Render + write this step's frames (on the capture cadence); any respawn above
                    # already re-parked its camera.
                    capture_done = capture.maybe_capture()

    except KeyboardInterrupt:
        print(f"\n[INFO] Simulation interrupted early by user at {timestep * step_dt:.2f}s!")
        print(f"[INFO] Proceeding to parse {total_contacts} gathered contacts...")

    if corruption_watch.tripped:
        print(f"\n[ERROR] PhysX GPU narrow-phase corruption detected at {timestep * step_dt:.2f}s "
              f"(Scene state is corrupted / fail to launch kernel) -- stopping early with "
              f"{total_contacts} contacts gathered before it. Contacts near the error are "
              f"discarded at parse time regardless; this just stops wasting GPU time past it.")

    # 7. Close and Cleanup
    contact_logger.flush()
    capture.close()
    env.close()

    # 8. PARSE CONTACT LOG STUFF
    if args_cli.record:
        # A capture run films a hand-picked object; folding it into contact_data/ would skew the
        # dataset's per-object sample. Skip the parse handoff entirely.
        print("[INFO] --record: skipping the contact-log parse handoff (capture run, not a "
              "data-gathering run).")
        return
    print("[INFO] Simulation finished. Parsing logs...")
    try:
        # Ask Kit which log file THIS process is writing (falling back to the "new since we
        # started" scrape of the shared dir) instead of guessing from mtimes -- the guess
        # stole another run's log whenever two simulations overlapped. See
        # mdp.resolve_kit_log_file and pipeline/contact_loop.py --num_workers.
        log_file_path = mdp.resolve_kit_log_file(KIT_LOG_DIR, pre_existing=_PRE_EXISTING_LOGS)
        print(f"[INFO] Using log file: {log_file_path}")

        with open(log_file_path, "r", errors="ignore") as f:
            is_ours = any("jackal_basic" in line for line in f)
        if not is_ours:
            raise RuntimeError(
                f"{log_file_path} contains no jackal_basic contacts -- it does not belong to "
                "this run. Leaving it untouched."
            )

        mdp.stage_log_for_background_parse(log_file_path, timestep, args_cli.num_envs)
    except Exception as e:
        print(f"[ERROR] Could not locate or process log file in {KIT_LOG_DIR}: {e}")


if __name__ == "__main__":
    main()
    simulation_app.close()
