# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to gather contacts with the Ridgeback+Franka mobile manipulator, driving the arm
through a sequence of TRULY RANDOM joint configurations instead of aiming (via IK) at any
particular end-effector position -- see play_RF.py for the goal-directed version this was forked
from.

Unlike the legged robots' random_joint_vel/ scripts (Anymal, H1), which drive every joint with an
independent random *velocity* target and get away with it because the robot's own mechanical
joint limits keep a leg from folding into itself, the Franka arm has no such protection --
RF_ContactsamplerEnvCfg spawns it with PhysX self-collision disabled
(articulation_props.enabled_self_collisions=False, see ridgebackfranka_contactsampler_env_cfg.py),
so raw per-joint randomization could walk the arm straight through its own links with no physical
response.

An earlier version of this script tried to route around that by using cuRobo's IK solver
(self_collision_check=True) to reach random nearby *positions* -- but that's still an IK
optimum: IK converges to whichever local solution its optimizer/seeds land on for a given target,
which is a biased, clustered subset of the joint space, not a uniform one. This version instead
does exactly what it says: samples joint ANGLES uniformly at random across the robot's own joint
limits (via cuRobo's `RobotWorld`, which draws bounded Halton-sequence samples -- quasi-random,
even coverage of the whole configuration space, no target/optimizer involved at all) and only
*afterwards* filters out any configuration that turns out to be in self-collision (checked via
cuRobo's self-collision sphere cost, the same mechanism the IK solver used internally, just
applied directly to random samples instead of as an optimization constraint). A large pool of
these self-collision-free random configurations is precomputed once at startup; every reset and
every periodic retarget during an episode just draws a fresh index from that pool.

Mobile-base + object placement: the robot's own base OBB is the LOWER bound (every placement is
at least outside/touching it), and the UPPER bound -- how far out the object may land -- is the
robot's kinematic ARM reach envelope (see compute_reach_envelope()), not an isotropic constant.
The envelope is deterministic, not empirical: panda_joint1 (base yaw) is swept through its full
range with panda_joint2 (shoulder) pinned at +90 deg and every other joint at 0 (the arm held
straight out, rotated through every azimuth), and the reach limit at each angle is read off the
end effector (panda_hand). Object placements are then sampled UNIFORMLY BY AREA (not uniform
around the boundary and then distance-capped, which biases density toward whichever direction has
the least reach) over the resulting region -- see generate_touching_poses(). --spawn_gap caps this
further if given; --spawn_area_jpg saves a top-down visualization of the resulting spawn area.

The arm target is re-sampled from the pool periodically throughout an episode -- every
``--retarget_interval_s`` seconds -- not just once at reset, so a single episode sweeps through
several random poses instead of driving to one and holding it (mirrors the "flailing" behavior of
the random_joint_vel/ scripts, just filtered to stay self-collision-free instead of raw joint
randomization with no check at all).

Command:
python scripts/random_joint_vel/play_RF.py --num_envs=64 --headless --usd_path=<obj.usd> \
    --contacts_to_generate=5000
"""

"""Launch Isaac Sim Simulator first."""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(_p for _p in _pl.Path(__file__).resolve().parents if (_p / "project_config.json").exists())))
from synreach_config import cfg
import argparse
import gc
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
# scripts/ itself, so `import matte_capture` resolves to the side-car next door rather than to
# IsaacLab's own top-level `scripts` package, which is also on sys.path.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import matte_capture
import object_lookup

# Default subject for --record runs (the presentation/video object), used when no --usd_path
# is given. Data-gathering runs are unaffected: without --record the env cfg's own default
# object is still used.
RECORD_DEFAULT_USD = str(cfg["objects_root"] / "Assets/ArchVis/Commercial/Seating/Rave.usd")

# Option B (preferred if this module is inside a package and NOT executed as __main__):
# Use a relative import — three dots go up two packages
# from ...tasks.manager_based.anymalnavobject.mdp import parse_contact_log  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Gather RF contacts with truly random, self-collision-filtered arm poses.")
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
object_lookup.add_args(parser)

parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--contacts_to_generate", type=int, default=10, help="Number of contacts to gather before terminating the simulation.")
parser.add_argument("--retarget_interval_s", type=float, default=1.5,
                     help="How often (seconds) each env's arm gets a fresh random pool pose while it hasn't "
                          "reset, on top of the one it always gets right after reset. Lower = the arm sweeps "
                          "through more distinct poses per episode; higher = it lingers longer at each one.")
parser.add_argument("--pool_size", type=int, default=100000,
                     help="Number of self-collision-free random arm joint configurations to precompute at "
                          "startup. Every reset/retarget draws two indices from this pool (spawn + target) "
                          "instead of solving IK -- bigger pools give more variety at the cost of a longer "
                          "one-time precompute.")
parser.add_argument("--self_collision_margin_m", type=float, default=0.0,
                     help="Minimum clearance (m) between the arm's own collision spheres for a random sample "
                          "to be accepted as self-collision-free. 0.0 = spheres may touch but not overlap "
                          "(cuRobo's default); raise it to reject near-misses too.")
parser.add_argument("--spawn_guard_steps", type=int, default=12,
                     help="If an env is already touching the object within this many real env.step() calls "
                          "of its own reset (both pool draws here are unconditioned on object position, so "
                          "spawning already in contact is common), reset it again immediately WITHOUT logging "
                          "it as a contact -- it wasn't reached by any actual arm motion. Default (12) covers "
                          "the first two real contact-logger reads at step_decimation=6 (the very first is "
                          "always dropped anyway as stale post-teleport PhysX data -- see ContactLogger). "
                          "Pass 0 to disable and log every contact, including at-spawn ones.")
parser.add_argument("--spawn_gap", type=float, default=None,
                     help="Absolute cap (m, from the robot's root) on how far the object's NEAR SURFACE may "
                          "spawn, on top of (i.e. additionally clamping) the robot's own empirical kinematic "
                          "ARM reach envelope -- see compute_reach_envelope() -- which is already "
                          "direction-dependent (e.g. much farther out front than to the sides/behind the "
                          "mobile base). Object placements are sampled UNIFORMLY BY AREA over the whole "
                          "resulting reachable region (see generate_touching_poses()), from the robot's OBB "
                          "boundary out to this cap. Defaults to (and can only ever shrink, never exceed) the "
                          "reach envelope's own farthest point.")
parser.add_argument("--spawn_area_jpg", type=str,
                     default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "spawn_area_debug_RF.jpg"),
                     help="Path to save a top-down JPG visualizing the robot OBB, the kinematic arm-reach "
                          "envelope, and the object spawn area (sampled from the same generate_touching_poses() "
                          "used at reset time). Pass an empty string to skip.")
parser.add_argument("--arm_direction_slice_deg", type=float, default=45.0,
                     help="Width (deg) of the azimuthal slice, centred on the direction from the robot root "
                          "to the object, that a pool config's first two arm joints (panda_joint1 base yaw + "
                          "panda_joint2 shoulder pitch -- the only two joints panda_link3's position depends "
                          "on, see _pool_direction_angles()) must point into to be eligible as an arm TARGET "
                          "(picked at reset AND at every mid-episode retarget). Restricts the arm to actually "
                          "swinging toward the object instead of wherever a self-collision-free pool sample "
                          "happens to point, upping the odds any given episode makes contact. Does NOT "
                          "constrain the SPAWN pose (init_joints) -- only where the arm is subsequently driven "
                          "TO. Pass >= 360 to disable (falls back to an unconstrained draw).")

parser.add_argument("--base_random_prob", type=float, default=0.01,
                     help="Probability, rolled independently for every env at every reset AND every "
                          "mid-episode retarget (see --retarget_interval_s), that the MOBILE BASE is also "
                          "given a random planar velocity command for that window instead of standing still. "
                          "The arm is efficient enough that it almost always reaches the object first, so "
                          "without this virtually every logged contact is an arm/hand contact and the base "
                          "itself never appears in the dataset. Set 0 to disable.")
parser.add_argument("--base_random_speed", type=float, default=0.75,
                     help="Peak magnitude (m/s) of the --base_random_prob velocity command; each draw uses a "
                          "magnitude uniform in [0.5x, 1.0x] of this. At the default 1.5s retarget interval "
                          "this moves the base ~0.6-1.1m per window, i.e. enough to cross the whole object "
                          "spawn area (which starts at the base OBB and is capped by the arm reach envelope).")
parser.add_argument("--base_random_cone_deg", type=float, default=360.0,
                     help="Width (deg) of the heading cone, centred on the direction from the robot root to "
                          "the object, that the --base_random_prob velocity is drawn from. 360 (default) = a "
                          "genuinely uniform random heading; lower it (e.g. 90) to bias the random drive "
                          "toward the object and get base contacts out of a much larger fraction of the "
                          "windows, at the cost of the heading no longer being uniform.")
parser.add_argument("--base_random_tuck_arm", action="store_true", default=False,
                     help="While a --base_random_prob window is active, drive the arm to its default (tucked) "
                          "configuration instead of a random pool pose. Without this the arm keeps flailing "
                          "toward the object during the base drive and usually still touches it first, so the "
                          "episode ends on an arm contact and the base charge is wasted. Recommended if base "
                          "contacts are the point.")
parser.add_argument("--env_spacing", type=float, default=None,
                     help="Distance (m) between env origins in the cloned grid. Defaults to the env cfg's "
                          "3.0 m, which is fine for data gathering but puts the neighbouring envs' objects "
                          "in shot when filming -- --record raises it to 30 m unless overridden here.")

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


# 2. Launch Simulator
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# 3. Isaac Lab/curobo/ Project Imports

from curobo.types.base import TensorDeviceType
from curobo.types.robot import RobotConfig
from curobo.util_file import get_robot_configs_path, join_path, load_yaml
from curobo.wrap.model.robot_world import RobotWorld, RobotWorldConfig
from curobo.geom.types import WorldConfig
# robot_cfg itself is built in main() (see build_rf_robot_cfg()), not here at import time -- it
# needs robot_obb (the mobile base's real footprint) to size a base collision sphere first.

from isaaclab.envs import ManagerBasedEnv
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from source.ContactSampler.ContactSampler.tasks.manager_based.contactsampler import mdp
# Ensure your task is registered so gym.make works, or import the config directly
# import ContactSampler.tasks

def generate_touching_poses(env, obb_robot, obb_object, num_poses,
                             reach_angles: np.ndarray, reach_radii: np.ndarray,
                             spawn_gap: float = None, batch_multiplier: int = 8, max_attempts: int = 20):
    """
    Returns (num_poses, 7) tensor [x, y, z, qw, qx, qy, qz]: the pose of the OBJECT, sampled
    UNIFORMLY BY AREA over the whole region the arm can actually reach.

    An earlier version of this sampled uniformly by arc length along the touching boundary (the
    Minkowski sum of the two OBBs) and then extended radially outward by a random amount capped
    by the reach envelope. That's uniform in ANGLE around the robot, not uniform in AREA: since
    the reachable band's radial depth varies hugely by direction (e.g. ~1.08m out front vs
    ~0.49m directly behind the mobile base — see compute_reach_envelope()), the same per-angle
    sample count gets squeezed into a much narrower band behind the robot than out front, so
    samples end up visibly denser there even though the arm can barely reach that area at all.

    This version instead does plain rejection sampling directly in Cartesian (x, y): draw
    candidates uniformly over a square bounding box sized to the arm's farthest possible reach,
    then keep only the ones where (a) the object (at a random yaw) doesn't overlap the robot's
    OBB -- a separating-axis test against the same 8 candidate face normals the old boundary-walk
    used, just as an in/out test instead of solving for the exact boundary point -- and (b) the
    object's NEAR surface (not its centre) along that direction is within the (optionally
    further --spawn_gap-capped) empirical kinematic reach envelope. Whatever survives is uniform
    BY AREA over the true (irregularly-shaped) reachable region, since acceptance is a simple
    geometric membership test on uniformly-sampled points -- exactly what direction-biased
    arc-length sampling can't give you.

    :param obb_robot: Dict containing "width" and "height"
    :param obb_object: Dict containing "width", "height", and "angle_offset"
    :param num_poses: Integer number of poses to generate.
    :param reach_angles/reach_radii: (N,) numpy arrays from compute_reach_envelope() -- the
        empirical, per-direction max reach of the arm, robot-root-local.
    :param spawn_gap: if given, an additional absolute cap (metres, from the robot's root) on the
        object's near-surface distance, on top of the per-direction reach_radii. None = no extra
        cap (use the raw reach envelope everywhere).
    """
    device = env.device
    w1 = float(obb_robot["width"])
    h1 = float(obb_robot["height"])
    w2 = float(obb_object["width"])
    h2 = float(obb_object["height"])
    r2 = float(obb_object.get("angle_offset", 0.0))

    x_max, x_min = w1 / 2.0, -w1 / 2.0
    y_max, y_min = h1 / 2.0, -h1 / 2.0

    # Candidate sampling box: big enough that the true reachable region is always fully inside
    # it. The object's CENTRE can end up farther from the origin than the raw reach limit, since
    # what must stay within reach is its NEAR surface -- pad by the object's own half-diagonal
    # (its worst-case centre-to-near-surface distance, whichever face/corner ends up pointing
    # back at the robot) to cover that. Candidates landing outside the true (generally
    # non-square, direction-dependent) reachable region are simply rejected below -- the square
    # box is just a cheap, guaranteed-to-cover superset to draw uniform candidates from.
    max_reach = float(reach_radii.max())
    if spawn_gap is not None:
        max_reach = min(max_reach, spawn_gap)
    obj_half_diag = 0.5 * math.sqrt(w2 ** 2 + h2 ** 2)
    box_half = max_reach + obj_half_diag

    n1_x = torch.tensor([1.0, 0.0, -1.0, 0.0], device=device)
    n1_y = torch.tensor([0.0, 1.0, 0.0, -1.0], device=device)

    def sample_batch(n: int) -> torch.Tensor:
        x = (torch.rand(n, device=device) * 2.0 - 1.0) * box_half
        y = (torch.rand(n, device=device) * 2.0 - 1.0) * box_half
        thetas = r2 + torch.rand(n, device=device) * 2 * math.pi
        c = torch.cos(thetas)
        s = torch.sin(thetas)

        # Separating-axis (not-overlapping) test: the object at (x,y,theta) does NOT overlap the
        # (fixed, axis-aligned) robot box iff at least one of the 8 candidate face normals (4
        # robot, 4 rotated-object) has its support-line inequality violated -- same construction
        # as the old boundary-walk's nx/ny/d, just evaluated as a containment test here.
        n2_x = torch.stack([c, -s, -c, s], dim=1)   # (n, 4)
        n2_y = torch.stack([s, c, -s, -c], dim=1)
        nx = torch.cat([n1_x.expand(n, -1), n2_x], dim=1)  # (n, 8)
        ny = torch.cat([n1_y.expand(n, -1), n2_y], dim=1)

        s1 = (torch.relu(nx) * x_max + torch.relu(-nx) * (-x_min) +
              torch.relu(ny) * y_max + torch.relu(-ny) * (-y_min))
        s2 = (w2 * torch.abs(nx * c.unsqueeze(1) + ny * s.unsqueeze(1))
              + h2 * torch.abs(-nx * s.unsqueeze(1) + ny * c.unsqueeze(1))) / 2.0
        d = s1 + s2  # (n, 8)

        violation = nx * x.unsqueeze(1) + ny * y.unsqueeze(1) - d
        not_overlapping = violation.max(dim=1).values >= 0.0

        # Reach test: near-surface distance along the ray from the origin through (x,y), same
        # "centre distance minus the object's own support distance along that ray" logic the old
        # radial-extension version used (see its comment history) -- just evaluated for an
        # arbitrary candidate point instead of only points already known to be on the boundary.
        dist = torch.sqrt(x * x + y * y).clamp(min=1e-6)
        rx, ry = x / dist, y / dist
        s2_ray = (w2 * torch.abs(rx * c + ry * s) + h2 * torch.abs(-rx * s + ry * c)) / 2.0
        near_surface_dist = dist - s2_ray

        ray_angle_np = torch.atan2(y, x).cpu().numpy()
        reach_at_angle_np = np.interp(ray_angle_np, reach_angles, reach_radii, period=2 * math.pi)
        reach_at_angle = torch.as_tensor(reach_at_angle_np, device=device, dtype=x.dtype)
        if spawn_gap is not None:
            reach_at_angle = torch.clamp(reach_at_angle, max=spawn_gap)
        within_reach = near_surface_dist <= reach_at_angle

        accept = not_overlapping & within_reach
        z = torch.zeros(n, device=device)
        qw = torch.cos(thetas / 2.0)
        qx = torch.zeros(n, device=device)
        qy = torch.zeros(n, device=device)
        qz = torch.sin(thetas / 2.0)
        return torch.stack([x, y, z, qw, qx, qy, qz], dim=1)[accept]

    collected = []
    total = 0
    attempts = 0
    batch_n = max(num_poses * batch_multiplier, 256)
    while total < num_poses and attempts < max_attempts:
        got = sample_batch(batch_n)
        if got.shape[0] > 0:
            collected.append(got)
            total += got.shape[0]
        attempts += 1

    if total == 0:
        raise RuntimeError(
            "[ERROR] generate_touching_poses: rejection sampling found no valid placements -- "
            "check reach_angles/reach_radii and OBB sizes."
        )
    pool = torch.cat(collected, dim=0)
    if total < num_poses:
        # Pad out the shortfall by resampling (with replacement) from what we already have,
        # rather than short-changing the caller (every reset_ids row needs a pose) or crashing.
        extra_idx = torch.randint(0, total, (num_poses - total,), device=device)
        pool = torch.cat([pool, pool[extra_idx]], dim=0)

    idx = torch.randperm(pool.shape[0], device=device)[:num_poses]
    return pool[idx]


# base_link's origin, expressed in panda_link0's own local frame -- i.e. "if you stand at
# panda_link0 facing its own local +X, where is the mobile base's centre?". Both prims share the
# same rest-pose rotation (the arm mount is a rigid, unrotated attachment -- confirmed by reading
# their ComputeLocalToWorldTransform() matrices directly off Collected_ridgeback_franka/
# ridgeback_franka.usd, both are the identity rotation), so this is a plain translation
# difference, no rotation math needed: base_link sits at world (0,0,0), panda_link0 at world
# (0.300, 0, 0.280) -> base_link is (-0.300, 0, -0.280) relative to panda_link0. The -0.280 in Z
# roughly spans the physical base body's height too (arm_mount_link, the plate panda_link0 bolts
# to, sits at the same Z as panda_link0 -- see BASE_SPHERE_Z_HALF_EXTENT below), so a sphere
# centred halfway down that offset naturally covers the base's real Z extent as well as its XY
# footprint. Re-derive both constants (e.g. via a one-off USD dump of
# ComputeLocalToWorldTransform() for /panda_mobile/base_link and /panda_mobile/panda_link0) if
# the robot USD's arm mount ever changes.
BASE_CENTER_REL_LINK0 = np.array([-0.300, 0.0, -0.140])   # XY centre + Z at the midpoint of the base's height
BASE_SPHERE_Z_HALF_EXTENT = 0.14                            # half of panda_link0's 0.28m mount height above base_link


def build_rf_robot_cfg(robot_obb: dict, tensor_args) -> RobotConfig:
    """Load cuRobo's stock Franka config (franka.yml) and inject a coarse collision-sphere
    approximation of the RIDGEBACK MOBILE BASE onto panda_link0 -- franka.yml, being just the
    bare arm, has zero knowledge the base even exists: its own two panda_link0 spheres are sized
    for the small arm-mount flange only (radius 0.03m), nowhere near the real ~0.95x0.81m base
    footprint. Without this, build_self_collision_free_joint_pool()'s self-collision filter can
    never reject a pose where the arm swings straight through the base -- which is exactly what
    was happening even with the actual arm-vs-itself spheres in place.

    panda_link0 is cuRobo's fixed kinematic ROOT, so any extra spheres added to it never move
    relative to it during FK -- exactly the "rigid, non-moving obstacle" the base needs to be
    modeled as. No need for cuRobo's extra_links/fixed_transform machinery: just more entries in
    panda_link0's own sphere list, in panda_link0's own local frame.

    The base's real XY footprint comes from `robot_obb` (the SAME base_link mesh OBB the rest of
    the script already computes for spawn placement -- one source of truth, no duplicated/stale
    numbers), split into a 2x2 grid so each sphere only needs to cover one quadrant rather than
    the whole footprint from a single sphere at the centre. Each sphere's radius is set to that
    quadrant's worst-case corner distance (its 3D half-diagonal, XY quadrant + Z half-extent)
    plus a ~15% margin, so the four spheres together fully cover the true footprint with a small
    safety buffer -- deliberately erring toward over- rather than under-coverage, since
    under-coverage is the exact bug this function exists to fix.

    Also requests `panda_link3` as an extra named kinematics link (on top of the ee_link,
    panda_hand, cuRobo always includes) -- franka.yml leaves `kinematics.link_names` unset, which
    defaults to JUST the ee_link (confirmed empirically: robot_world.get_kinematics(q).link_names
    == ['panda_hand'] with the stock config, links_position of shape (b, 1, 3) -- no panda_link0,
    no panda_link1/2/3/etc, regardless of what's in collision_link_names/mesh_link_names). Without
    this, _pool_direction_angles() (which needs panda_link3's FK position -- the first link in the
    chain whose pose depends on ONLY panda_joint1/2, see its docstring -- panda_link1 and
    panda_link2 both sit exactly ON the joint1 rotation axis with zero radial offset, confirmed
    empirically: their XY position is (0, 0) for every sampled joint config, so they can't carry
    any direction information at all) has nothing to index and raises ValueError: 'panda_link3'
    is not in list.
    """
    config_file = load_yaml(join_path(get_robot_configs_path(), "franka.yml"))
    config_file["robot_cfg"]["kinematics"]["link_names"] = ["panda_link3"]
    spheres_cfg = load_yaml(join_path(get_robot_configs_path(), "spheres/franka_mesh.yml"))

    half_extent_xy = np.array([robot_obb["width"], robot_obb["height"]]) / 2.0
    quadrant_half_extent = np.array([half_extent_xy[0] / 2.0, half_extent_xy[1] / 2.0, BASE_SPHERE_Z_HALF_EXTENT])
    base_sphere_radius = float(np.linalg.norm(quadrant_half_extent)) * 1.15

    base_spheres = []
    for sx in (-0.5, 0.5):
        for sy in (-0.5, 0.5):
            center = BASE_CENTER_REL_LINK0 + np.array([sx * half_extent_xy[0], sy * half_extent_xy[1], 0.0])
            base_spheres.append({"center": center.tolist(), "radius": base_sphere_radius})
    print(f"[INFO] Added {len(base_spheres)} base collision spheres to panda_link0 "
          f"(radius={base_sphere_radius:.3f}m, covering the {robot_obb['width']:.3f}x{robot_obb['height']:.3f}m "
          f"base footprint) so the self-collision pool actually rejects arm-vs-base poses.")

    spheres_cfg["collision_spheres"]["panda_link0"] = spheres_cfg["collision_spheres"]["panda_link0"] + base_spheres
    # NOTE: must pass the already-loaded/augmented DICT here, not the "spheres/franka_mesh.yml"
    # filename string franka.yml normally has -- CudaRobotGeneratorConfig only re-resolves that
    # field from disk when it's still a str (see cuda_robot_generator.py), and uses a dict as-is.
    config_file["robot_cfg"]["kinematics"]["collision_spheres"] = spheres_cfg["collision_spheres"]

    return RobotConfig.from_dict(config_file, tensor_args)


def _keep_arm_extends_beyond_base(robot_world, q: torch.Tensor, base_center_xy: np.ndarray,
                                   base_half_extent_xy: np.ndarray) -> torch.Tensor:
    """Boolean keep-mask (True = keep), one per row of `q`: rejects configs where EVERY arm link
    -- panda_link1 through the fingers, i.e. everything but the (always-at-the-mount) fixed root
    panda_link0 -- has its XY position (panda_link0-frame) inside the base's own rectangular
    footprint. Those configs have the whole arm tucked in directly above the base: even though
    they're self-collision-free, they never extend far enough out to reach anything spawned
    outside the base's own OBB (which is every object -- see generate_touching_poses), so they're
    dead weight in the pool. Uses the EXACT base footprint (robot_obb's width/height, no margin)
    since this is a reachability/usefulness filter, not the deliberately-oversized safety margin
    build_rf_robot_cfg()'s collision spheres use.

    q: (b, dof) candidate joint configs, cuRobo joint order (same as robot_world.kinematics).
    """
    state = robot_world.get_kinematics(q)
    link_pos = state.links_position  # (b, n_links, 3), panda_link0-frame
    if "panda_link0" in state.link_names:
        keep_idx = [i for i, n in enumerate(state.link_names) if n != "panda_link0"]
        link_pos = link_pos[:, keep_idx, :]

    center = torch.as_tensor(base_center_xy, device=link_pos.device, dtype=link_pos.dtype)
    half_extent = torch.as_tensor(base_half_extent_xy, device=link_pos.device, dtype=link_pos.dtype)
    inside = (link_pos[..., :2] - center).abs() <= half_extent  # (b, n_links, 2)
    link_inside_footprint = inside.all(dim=-1)                  # (b, n_links)
    all_links_above_base = link_inside_footprint.all(dim=-1)    # (b,)
    return ~all_links_above_base


def _pool_direction_angles(robot_world, q: torch.Tensor, link_name: str = "panda_link3") -> torch.Tensor:
    """Azimuthal angle (panda_link0-frame XY, atan2) that a config's FIRST TWO arm joints --
    panda_joint1 (base yaw) and panda_joint2 (shoulder pitch) -- point the arm in, for every row
    of `q`. `link_name`'s FK position depends on ONLY those two joints: panda_link1 and
    panda_link2 both sit exactly ON the joint1 rotation axis (radial offset zero -- confirmed
    empirically: their XY position is (0, 0) regardless of ANY joint value, so neither can carry
    direction information at all). panda_link3 is the first link in the chain with a nonzero
    radial offset, and -- since that offset is a FIXED translation applied after panda_joint1's
    and panda_joint2's rotations but before panda_joint3's own rotation -- its position is
    entirely determined by joints 1-2 and completely unaffected by joints 3-7 (also confirmed
    empirically: sweeping joint3/4 with joint1/2 held fixed moves panda_link3's XY by exactly
    zero). So this is exactly "which way the arm's first two joints are pointing", isolated from
    the rest of the pose. Used to filter RANDOM_JOINT_POOL draws down to ones that point toward
    wherever the object actually is (see --arm_direction_slice_deg).
    """
    state = robot_world.get_kinematics(q)
    link_idx = state.link_names.index(link_name)
    pos = state.links_position[:, link_idx, :2]  # (b, 2), panda_link0-frame
    return torch.atan2(pos[:, 1], pos[:, 0])


def build_direction_lookup(pool_dir_angles: torch.Tensor):
    """Precompute ONCE (right after the pool itself is built -- `pool_dir_angles` never changes
    over the run): the pool's own indices sorted by direction angle, tripled and offset by +-2*pi
    so a circular angular-window query can be answered by binary search instead of the O(n,
    pool_size) boolean mask sample_pool_idx_towards_direction() used to build on EVERY call (every
    reset AND every mid-episode retarget). That mask -- plus the same-shape random-score tensor
    scored against it -- lived in PyTorch's own CUDA caching allocator, a separate pool from
    PhysX's own GPU allocator (see build_self_collision_free_joint_pool()'s cleanup comment for
    the same fact re: cuRobo's RobotWorld). PyTorch keeps that peak block cached rather than
    cudaFree-ing it back to the driver, so it's VRAM permanently unavailable to PhysX for the rest
    of the process -- and since its size is `num_envs_resetting_or_retargeting_this_step *
    pool_size`, not something num_envs shrinks proportionally (pool_size is a constant regardless
    of num_envs), cutting num_envs doesn't cut this cost anywhere near as much as you'd expect,
    which is exactly why lowering num_envs alone didn't fix RF's OOM.

    Returns (ext_angles, ext_idx): both length 3*pool_size, ext_angles sorted ascending. Querying
    entries within `half_slice_rad` of some `target_angle` becomes "the ext_idx slice between
    searchsorted(ext_angles, target_angle - half_slice_rad) and
    searchsorted(ext_angles, target_angle + half_slice_rad)" -- see
    sample_pool_idx_towards_direction().
    """
    sorted_angles, sort_idx = torch.sort(pool_dir_angles)
    two_pi = 2.0 * math.pi
    ext_angles = torch.cat([sorted_angles - two_pi, sorted_angles, sorted_angles + two_pi])
    ext_idx = sort_idx.repeat(3)
    return ext_angles, ext_idx


def sample_pool_idx_towards_direction(ext_angles: torch.Tensor, ext_idx: torch.Tensor, pool_size: int,
                                       target_angles: torch.Tensor, half_slice_rad: float) -> torch.Tensor:
    """One random pool index per row of `target_angles`, restricted to pool entries whose own
    direction (see _pool_direction_angles()) falls within `half_slice_rad` of that row's target
    direction (angular distance, wrapped correctly around +-pi).

    O(n) GPU memory (n = target_angles.shape[0]), NOT O(n * pool_size): `ext_angles`/`ext_idx`
    (see build_direction_lookup()) are precomputed once for the whole run, so answering a query is
    two torch.searchsorted() calls (vectorized binary search against that fixed sorted array) to
    find the [left, right) index window that falls within the slice, followed by drawing one
    uniformly random position inside that window per row -- equivalent to the old
    random-score-then-argmax-over-the-whole-pool trick, just without ever materializing a
    (n, pool_size) tensor to do it.

    Rows with NO pool entry inside the slice (e.g. a target direction close behind panda_joint1's
    own hard limit, where nothing in the pool points that far around) fall back to an
    unconstrained uniform draw over the WHOLE pool for that row, rather than raising or leaving
    the target unset -- same fallback the old version had.
    """
    device = target_angles.device
    n = target_angles.shape[0]

    lo = target_angles - half_slice_rad
    hi = target_angles + half_slice_rad
    left = torch.searchsorted(ext_angles, lo)
    right = torch.searchsorted(ext_angles, hi)
    count = (right - left).clamp(min=0)

    no_match = count == 0
    # count==0 rows would divide-by-zero below; clamp to 1 there since those rows get overwritten
    # by the unconstrained fallback draw afterwards anyway.
    safe_count = count.clamp(min=1)
    offset = (torch.rand(n, device=device) * safe_count.to(target_angles.dtype)).long()
    flat_pos = (left + offset).clamp(max=ext_angles.shape[0] - 1)
    chosen = ext_idx[flat_pos]

    if no_match.any():
        chosen = chosen.clone()
        chosen[no_match] = torch.randint(0, pool_size, (int(no_match.sum().item()),), device=device)

    return chosen


def sample_random_base_velocity(n: int, speed: float, cone_half_rad: float,
                                obj_dir_angles: torch.Tensor, device) -> torch.Tensor:
    """Random planar velocity command for the mobile base, in the ROBOT BASE frame (the frame the
    action's prismatic x/y base joints act in -- same frame the object-approach block below feeds).

    Heading is uniform in `obj_dir_angles +/- cone_half_rad`; at the default
    --base_random_cone_deg=360 that half-width is pi, i.e. a uniform heading over the full circle
    and `obj_dir_angles` drops out entirely. Magnitude is uniform in [0.5, 1.0] * speed so the
    draw never comes out as a near-zero command that does nothing for the whole window.

    :param obj_dir_angles: (n,) heading (rad, robot base frame) from the robot root to the object.
    """
    angle = obj_dir_angles + (torch.rand(n, device=device) * 2.0 - 1.0) * cone_half_rad
    mag = speed * (0.5 + 0.5 * torch.rand(n, device=device))
    return torch.stack([mag * torch.cos(angle), mag * torch.sin(angle)], dim=-1)


def roll_base_random_drive(env_ids: torch.Tensor, obj_dir_angles: torch.Tensor, actions: torch.Tensor,
                           base_random_active: torch.Tensor, random_arm_target: torch.Tensor,
                           tuck_arm_target, prob: float, speed: float, cone_half_rad: float) -> int:
    """Roll --base_random_prob for `env_ids` and write the resulting base velocity command straight
    into `actions[:, 7:10]` (x, y, yaw), in place.

    Why this exists: the arm reaches the object first in nearly every episode, so essentially every
    logged contact is an arm/hand contact and the mobile BASE never shows up in the dataset. This
    gives each env, at every reset and every retarget, a small chance of driving its base off in a
    random direction for that window instead -- which is the only way the base body itself ever
    runs into the object.

    A window lasts exactly until the env's next roll (its next retarget, or its next reset,
    whichever comes first), so it is --retarget_interval_s long at most. `base_random_active`
    tracks who is mid-window: an env that was driving and rolls a miss gets its base command
    cleared here, and an env that was NOT driving keeps whatever base command it already had (i.e.
    an in-progress object-approach from the block further down is never stomped on).

    :param env_ids: (k,) envs to roll for -- freshly reset envs, or envs due for a retarget.
    :param obj_dir_angles: (k,) robot-base-frame heading to the object, one per entry of env_ids.
    :param tuck_arm_target: (7,) arm target to hold during a window (--base_random_tuck_arm), or
        None to let the arm keep its random pool pose.
    :return: how many envs started a new random-drive window.
    """
    if env_ids.numel() == 0 or prob <= 0.0:
        return 0
    device = actions.device
    hit = torch.rand(env_ids.numel(), device=device) < prob

    # Envs whose window just ended: hand the base back to the approach logic by zeroing its command.
    ended = base_random_active[env_ids] & ~hit
    if ended.any():
        actions[env_ids[ended], 7:10] = 0.0
    base_random_active[env_ids] = hit

    if hit.any():
        hit_ids = env_ids[hit]
        actions[hit_ids, 7:9] = sample_random_base_velocity(
            hit_ids.numel(), speed, cone_half_rad, obj_dir_angles[hit], device
        )
        actions[hit_ids, 9] = 0.0  # no yaw, same as the approach block
        if tuck_arm_target is not None:
            random_arm_target[hit_ids] = tuck_arm_target
    return int(hit.sum().item())


def build_self_collision_free_joint_pool(robot_cfg, tensor_args, pool_size, robot_obb: dict,
                                          self_collision_margin_m=0.0, max_attempts=20):
    """Precompute a pool of `pool_size` arm joint configurations that are (a) drawn UNIFORMLY at
    random across the robot's own joint limits, (b) filtered to keep only the ones that don't
    self-collide -- i.e. "random angles, checked for self-collision after", not an IK solution --
    and (c) filtered to reject configs where the whole arm stays tucked in directly above the
    base's own footprint (see _keep_arm_extends_beyond_base()) and could therefore never reach an
    object spawned outside it.

    Also returns each surviving config's `_pool_direction_angles()` value -- computed here, before
    `robot_world` is torn down below, since that's the only place this function still has kinematics
    available -- so callers can later restrict which pool entries are eligible as an arm TARGET to
    ones actually pointing toward the object (see --arm_direction_slice_deg /
    sample_pool_idx_towards_direction()).

    Uses cuRobo's `RobotWorld`: `.sample()` draws bounded Halton-sequence samples (quasi-random,
    even coverage of the whole joint space -- no target position or optimizer involved) and
    `.validate()` rejects any whose self-collision spheres overlap or that violate joint bounds.
    `RobotWorld` always also evaluates a world-collision term even when we only care about self-
    collision, so a trivial empty `WorldConfig` (zero obstacles) is supplied -- that term is then
    always satisfied and has no effect beyond letting the self-collision/bounds checks run.

    Sampling is retried (accumulating across calls) up to `max_attempts` times in case the
    combined acceptance rate is low, since a single `.sample()` call can return fewer than
    requested even before the above-base filter removes any more.
    """
    base_center_xy = BASE_CENTER_REL_LINK0[:2]
    base_half_extent_xy = np.array([robot_obb["width"], robot_obb["height"]]) / 2.0

    with torch.enable_grad():
        robot_world = RobotWorld(
            RobotWorldConfig.load_from_config(
                robot_cfg,
                world_model=WorldConfig(),
                tensor_args=tensor_args,
                self_collision_activation_distance=self_collision_margin_m,
            )
        )

        collected = []
        total = 0
        attempts = 0
        rejected_above_base = 0
        while total < pool_size and attempts < max_attempts:
            batch = robot_world.sample(pool_size - total, mask_valid=True)
            if batch.shape[0] > 0:
                keep = _keep_arm_extends_beyond_base(robot_world, batch, base_center_xy, base_half_extent_xy)
                rejected_above_base += int((~keep).sum().item())
                batch = batch[keep]
            if batch.shape[0] > 0:
                collected.append(batch)
                total += batch.shape[0]
            attempts += 1

        if not collected:
            raise RuntimeError(
                "[ERROR] Could not find any self-collision-free random joint configurations that also "
                "extend beyond the base -- check franka.yml's self-collision sphere config and "
                "BASE_CENTER_REL_LINK0."
            )

        pool = torch.cat(collected, dim=0)

        # Direction each pool entry's first two joints point the arm in -- must happen HERE, while
        # `robot_world` (and its kinematics chain) is still alive, not after the teardown below.
        pool_dir_angles = _pool_direction_angles(robot_world, pool)

        # Release cuRobo's RobotWorld now -- only the small `pool`/`pool_dir_angles` tensors
        # collected above are still needed. RobotWorld (kinematics chain + self-collision checker)
        # is a sizeable, persistent CUDA allocation that lives in PyTorch's OWN caching allocator,
        # a completely separate pool from PhysX's own GPU allocator. Just letting `robot_world` go
        # out of scope leaves that memory sitting "free" inside PyTorch's cache, reusable by more
        # torch tensors but NOT returned to the driver -- so it would still be unavailable to
        # PhysX. `empty_cache()` actually cudaFree()s it, so it's real free VRAM again by the time
        # the caller creates `ManagerBasedEnv` (which is what allocates PhysX's num_envs-scaled
        # buffers) right after this function returns.
        del robot_world
        gc.collect()
        torch.cuda.empty_cache()

    if pool.shape[0] < pool_size:
        print(f"[WARNING] Only found {pool.shape[0]}/{pool_size} usable random joint configs "
              f"(self-collision-free AND extending beyond the base) after {attempts} sampling "
              f"round(s); pool is smaller than requested.")
    print(f"[INFO] Rejected {rejected_above_base} additional self-collision-free samples whose "
          f"whole arm stayed above the base footprint.")
    return pool, pool_dir_angles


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


import matplotlib
matplotlib.use('Agg') # Set backend to non-interactive before importing pyplot
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

def compute_reach_envelope(env, robot_asset, arm_joint_idx: torch.Tensor, pos_limits: torch.Tensor,
                            ee_body_idx: int, num_bins: int = 72, num_joint1_samples: int = 360):
    """Deterministic, per-angle max-reach envelope (robot-ROOT-local X/Y). Instead of an
    empirical sweep over many random joint configurations, this holds the arm in a single fixed
    "reach straight out" pose -- panda_joint2 (shoulder pitch) pinned at +90 deg, every other
    joint besides panda_joint1 pinned at 0 (each individually clamped to that joint's own limits
    if 0/90 deg isn't actually reachable there -- e.g. panda_joint4's real range never includes
    0) -- and sweeps ONLY panda_joint1 (the arm's base yaw) through its full range. Since joint1
    IS the arm's azimuthal rotation about panda_link0, this alone traces the reach envelope
    directly: one measured point per swept angle, not a binned/interpolated max over noisy random
    samples the way a pool-based sweep would need.

    The reach LIMIT at each angle is the END EFFECTOR body's (`ee_body_idx`, panda_hand) own
    position, relative to the robot's own ROOT (the same reference frame robot_obb /
    generate_touching_poses use, so this composes directly with them) -- not the whole arm's
    silhouette, since it's specifically the hand that needs to reach an object's surface.

    This is real forward kinematics through the actual articulation (via reset_to() + reading
    back body_pos_w), not an analytic Jacobian/geometric model -- same reasoning
    play_H1_IKPO.py's compute_reach_envelope() uses: teleporting a real configuration and reading
    back a real body position can't be wrong about what the arm can actually reach the way an
    analytic model (easy to get a joint's sign/offset convention subtly wrong) can be.

    Exploits num_envs as a parallel batch of independent probe configurations per reset_to() call
    -- cheap, since this is a kinematics-only write (no physics stepping). Uses torch.no_grad()
    (not inference_mode) for the same reason the warm-up step earlier in main() does: inference
    tensors would break the REAL reset_to() calls the main loop makes afterwards.

    Returns (bin_centers, bin_max_radius): both (num_bins,) numpy arrays spanning [-pi, pi).
    """
    device = env.device
    num_envs = env.num_envs

    lower = pos_limits[:, 0].cpu().numpy()
    upper = pos_limits[:, 1].cpu().numpy()
    joint1_sweep = np.linspace(lower[0], upper[0], num_joint1_samples)

    def clamp_report(arm_idx: int, target: float, label: str) -> float:
        lo, hi = float(lower[arm_idx]), float(upper[arm_idx])
        clamped = min(max(target, lo), hi)
        if not math.isclose(clamped, target, abs_tol=1e-6):
            print(f"[WARNING] compute_reach_envelope: {label}'s target {math.degrees(target):.1f} deg is "
                  f"outside its own limits [{math.degrees(lo):.1f}, {math.degrees(hi):.1f}] deg; "
                  f"clamped to {math.degrees(clamped):.1f} deg.")
        return clamped

    joint2_fixed = clamp_report(1, math.pi / 2.0, "panda_joint2")
    other_fixed = [clamp_report(i, 0.0, f"panda_joint{i + 1}") for i in range(2, 7)]

    probe_arm_np = np.zeros((num_joint1_samples, 7), dtype=np.float32)
    probe_arm_np[:, 0] = joint1_sweep
    probe_arm_np[:, 1] = joint2_fixed
    probe_arm_np[:, 2:7] = other_fixed
    probe_arm = torch.as_tensor(probe_arm_np, device=device)

    canonical_root = robot_asset.data.default_root_state[:, 0:7].clone()
    zero_root_vel = torch.zeros((num_envs, 6), device=device)
    default_joints = robot_asset.data.default_joint_pos.clone()
    aff_object = env.scene["aff_object"]
    default_obj_pose = aff_object.data.default_root_state[:, 0:7].clone()
    zero_obj_vel = torch.zeros((num_envs, 6), device=device)
    all_ids = torch.arange(num_envs, device=device)

    points = []
    with torch.no_grad():
        for start in range(0, num_joint1_samples, num_envs):
            chunk = probe_arm[start:start + num_envs]
            n = chunk.shape[0]
            probe_joints = default_joints[:n].clone()
            probe_joints[:, arm_joint_idx] = chunk

            reset_state = {
                "articulation": {
                    "robot": {
                        "root_pose": canonical_root[:n],
                        "root_velocity": zero_root_vel[:n],
                        "joint_position": probe_joints,
                        "joint_velocity": torch.zeros_like(probe_joints),
                    }
                },
                "rigid_object": {
                    "aff_object": {"root_pose": default_obj_pose[:n], "root_velocity": zero_obj_vel[:n]},
                },
                "deformable_object": {},
                "gripper": {},
            }
            env.reset_to(reset_state, env_ids=all_ids[:n], is_relative=True)

            root_pos = robot_asset.data.root_pos_w[:n, 0:2]         # (n, 2)
            ee_pos = robot_asset.data.body_pos_w[:n, ee_body_idx, 0:2]  # (n, 2)
            points.append((ee_pos - root_pos).cpu().numpy())

    pts = np.concatenate(points, axis=0)  # (num_joint1_samples, 2)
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
    # panda_joint1's own range may not cover the full circle (real Franka: roughly +-166 deg,
    # leaving a narrow dead zone directly behind panda_link0 the arm can never rotate into at
    # all) -- fill any such uncovered bins from the nearest swept angle, same fallback the old
    # pool-based version used for under-sampled bins, so generate_touching_poses() always has a
    # complete envelope to interpolate over.
    if not bin_has_data.all():
        have = np.nonzero(bin_has_data)[0]
        for b in np.nonzero(~bin_has_data)[0]:
            nearest = have[np.argmin(np.minimum(np.abs(have - b), num_bins - np.abs(have - b)))]
            bin_max[b] = bin_max[nearest]

    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    return bin_centers, bin_max


def compute_pool_ee_positions(env, robot_asset, arm_joint_idx: torch.Tensor, joint_pool: torch.Tensor,
                               ee_body_idx: int) -> np.ndarray:
    """Real forward kinematics (via reset_to() + reading back body_pos_w -- same technique
    compute_reach_envelope() uses) for every joint configuration in `joint_pool` (the SAME
    self-collision-free RANDOM_JOINT_POOL the play loop actually draws spawn/target poses from,
    not the idealized "arm held straight out, swept through azimuth" probe compute_reach_envelope
    uses). Returns (n_poses, 2): each pose's end-effector (panda_hand) position, robot-root-local
    XY -- so the play loop's real spawn/target distribution can be plotted directly on top of the
    (necessarily more conservative) kinematic reach envelope, instead of only ever seeing the
    idealized envelope on the debug jpg.

    Batches `joint_pool` through env.num_envs probes per reset_to() call, exactly like
    compute_reach_envelope(); no physics stepping, so this is cheap relative to the pool's own
    build_self_collision_free_joint_pool() precompute.
    """
    device = env.device
    num_envs = env.num_envs
    n_poses = joint_pool.shape[0]

    canonical_root = robot_asset.data.default_root_state[:, 0:7].clone()
    zero_root_vel = torch.zeros((num_envs, 6), device=device)
    default_joints = robot_asset.data.default_joint_pos.clone()
    aff_object = env.scene["aff_object"]
    default_obj_pose = aff_object.data.default_root_state[:, 0:7].clone()
    zero_obj_vel = torch.zeros((num_envs, 6), device=device)
    all_ids = torch.arange(num_envs, device=device)

    points = []
    with torch.no_grad():
        for start in range(0, n_poses, num_envs):
            chunk = joint_pool[start:start + num_envs]
            n = chunk.shape[0]
            probe_joints = default_joints[:n].clone()
            probe_joints[:, arm_joint_idx] = chunk

            reset_state = {
                "articulation": {
                    "robot": {
                        "root_pose": canonical_root[:n],
                        "root_velocity": zero_root_vel[:n],
                        "joint_position": probe_joints,
                        "joint_velocity": torch.zeros_like(probe_joints),
                    }
                },
                "rigid_object": {
                    "aff_object": {"root_pose": default_obj_pose[:n], "root_velocity": zero_obj_vel[:n]},
                },
                "deformable_object": {},
                "gripper": {},
            }
            env.reset_to(reset_state, env_ids=all_ids[:n], is_relative=True)

            root_pos = robot_asset.data.root_pos_w[:n, 0:2]
            ee_pos = robot_asset.data.body_pos_w[:n, ee_body_idx, 0:2]
            points.append((ee_pos - root_pos).cpu().numpy())

    return np.concatenate(points, axis=0)


def _rotated_rect_corners(cx: float, cy: float, w: float, h: float, yaw: float) -> np.ndarray:
    """4 corners (CCW) of a w x h rectangle centred at (cx, cy), rotated by yaw radians."""
    hw, hh = w / 2.0, h / 2.0
    local = np.array([[hw, hh], [-hw, hh], [-hw, -hh], [hw, -hh]])
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    return local @ R.T + np.array([cx, cy])


def save_spawn_area_jpg(env, robot_obb: dict, obj_obb: dict, spawn_gap: float,
                         reach_angles: np.ndarray, reach_radii: np.ndarray,
                         save_path: str, n_samples: int = 4000, ee_xy: np.ndarray = None):
    """Top-down (robot-root-local X/Y) visualization of the robot's OBB, its empirical
    per-direction kinematic ARM reach envelope, and the region the object's centre can spawn
    in -- the spawn-area scatter is built by literally sampling generate_touching_poses() the
    same way the play loop does at reset time, not an analytic approximation of the boundary
    shape. Ported from play_H1_IKPO.py's version of this function.

    :param ee_xy: optional (n, 2) array of end-effector XY positions (robot-root-local, from
        compute_pool_ee_positions()) for the actual RANDOM_JOINT_POOL configurations the play
        loop draws spawn/target arm poses from -- plotted as a separate scatter so the real
        reachable-pose distribution can be compared against the idealized reach envelope.
    """
    samples = generate_touching_poses(
        env, robot_obb, obj_obb, n_samples, reach_angles=reach_angles, reach_radii=reach_radii, spawn_gap=spawn_gap
    ).cpu().numpy()
    xs, ys, qws, qzs = samples[:, 0], samples[:, 1], samples[:, 3], samples[:, 6]

    w1, h1 = float(robot_obb["width"]), float(robot_obb["height"])
    w2, h2 = float(obj_obb["width"]), float(obj_obb["height"])

    fig, ax = plt.subplots(figsize=(8, 8))

    # Kinematic reach envelope (from compute_reach_envelope): where the end effector (panda_hand)
    # can go with the arm held straight out (shoulder at +90 deg) and rotated to face each
    # direction, as a function of direction from the robot's root.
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

    # Actual end-effector positions for the RANDOM_JOINT_POOL configs (real FK, see
    # compute_pool_ee_positions()) -- drawn on top of everything else so the true reachable-pose
    # distribution isn't hidden under the (denser) object-spawn scatter.
    if ee_xy is not None and len(ee_xy) > 0:
        ax.scatter(ee_xy[:, 0], ee_xy[:, 1], s=3, alpha=0.35, color="tab:purple",
                   label=f"sampled arm EE positions ({len(ee_xy)} pool configs)", zorder=5)

    robot_rect = mpatches.Rectangle((-w1 / 2, -h1 / 2), w1, h1, linewidth=2, edgecolor="tab:blue",
                                     facecolor="tab:blue", alpha=0.15, label="robot OBB")
    ax.add_patch(robot_rect)

    ax.annotate("", xy=(w1 / 2 + 0.2, 0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color="tab:blue", lw=2))
    ax.text(w1 / 2 + 0.25, 0, "front (+X)", color="tab:blue", va="center")

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("robot-root-local X (m, forward)")
    ax.set_ylabel("robot-root-local Y (m, left)")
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


def main():
    # 4. Environment Configuration
    # We grab the default config and override with CLI args
    from source.ContactSampler.ContactSampler.tasks.manager_based.contactsampler.ridgebackfranka_contactsampler_env_cfg import RF_ContactsamplerEnvCfg # Update this import path
    env_cfg = RF_ContactsamplerEnvCfg()

    MAX_EPISODE_DURATION = 12

    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device
    #Ensures new contacts are found evey time
    env_cfg.seed = random.randint(1,1000000)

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

    # cuRobo robot config for kinematics/self-collision: franka.yml (the bare Franka arm) plus a
    # coarse base collision sphere sized from robot_obb -- see build_rf_robot_cfg() docstring for
    # why the stock config alone lets the arm swing straight through the mobile base undetected.
    # Deliberately done BEFORE `ManagerBasedEnv` below (needs only a device string, not `env`,
    # so there's no ordering dependency forcing it later) -- see build_self_collision_free_
    # joint_pool()'s own cleanup for why: cuRobo's RobotWorld is a sizeable persistent CUDA
    # allocation in PyTorch's OWN allocator (separate from PhysX's), and it's explicitly freed
    # back to the driver before `ManagerBasedEnv` allocates PhysX's num_envs-scaled GPU buffers,
    # instead of sitting resident and competing with them for VRAM.
    tensor_args = TensorDeviceType(device=args_cli.device)
    robot_cfg = build_rf_robot_cfg(robot_obb, tensor_args)

    # --- Precompute the pool of self-collision-free random arm joint configurations ---
    # See build_self_collision_free_joint_pool() docstring: uniform random samples across the
    # robot's own joint limits, filtered (not IK-solved) to reject self-colliding ones AND ones
    # where the whole arm stays tucked in above the base (can't reach anything outside it). Every
    # reset/retarget below just draws indices from this pool -- no per-step IK solving.
    RANDOM_JOINT_POOL, POOL_DIR_ANGLES = build_self_collision_free_joint_pool(
        robot_cfg, tensor_args, args_cli.pool_size, robot_obb,
        self_collision_margin_m=args_cli.self_collision_margin_m,
    )
    POOL_SIZE = RANDOM_JOINT_POOL.shape[0]
    print(f"[INFO] Precomputed {POOL_SIZE} usable (self-collision-free, extends-beyond-base) "
          f"random arm joint configurations.")

    # Built ONCE here (not per-call) -- see build_direction_lookup()/sample_pool_idx_towards_
    # direction() docstrings for why this replaces an O(n, pool_size) per-call tensor with an
    # O(n) one.
    POOL_DIR_EXT_ANGLES, POOL_DIR_EXT_IDX = build_direction_lookup(POOL_DIR_ANGLES)

    # Half-width (rad) of the --arm_direction_slice_deg azimuthal slice arm TARGET draws get
    # restricted to (see sample_pool_idx_towards_direction()). >= 360 deg -> half-slice >= pi,
    # which makes every pool entry's direction diff (always <= pi after wrapping) pass -- i.e.
    # the constraint is a no-op, same as the old plain torch.randint() draw.
    arm_direction_half_slice_rad = math.radians(args_cli.arm_direction_slice_deg) / 2.0

    # 5. Create Environment
    # Using the manager-based env directly skips the RL wrappers -- created AFTER the cuRobo
    # block above and its explicit torch.cuda.empty_cache(), so PhysX gets first claim on
    # whatever VRAM is free at this point instead of sharing it with a still-resident RobotWorld.
    env = ManagerBasedEnv(cfg=env_cfg)

    # Warm-up step: PhysX only finishes cooking collision meshes (convex decomposition)
    # once the simulation has run at least one physics step. Use no_grad (not
    # inference_mode) since inference_mode permanently marks persistent asset buffers
    # (e.g. joint_pos) as inference tensors, breaking later in-place writes from
    # env.reset_to() outside that context.
    with torch.no_grad():
        env.step(torch.zeros((env.num_envs, 10), device=env.device))

    # sim.dt=1/120, decimation=2 -> env.step()=1/60s; step_decimation=6 -> logger slot
    # spacing=0.1s (6 steps); history_length=10 slots -> a touch takes up to history_length *
    # step_decimation = 60 real env.step() calls (60/60s = 1.0s) after it first appears to
    # propagate to the oldest slot and fire the log (matches play_H1.py / play_Anymal.py).
    # spawn_guard_steps (see --spawn_guard_steps) short-circuits that wait for touches that were
    # already present right after reset, instead of logging them ~1.0s later as if achieved.
    contact_logger = mdp.ContactLogger(
        env, buffer_size=300, history_length=5, step_decimation=12, gather_mode="random_joint_vel",
        spawn_guard_steps=args_cli.spawn_guard_steps,
    )
    # `max_shapes` is PhysX's actual post-cook collision-shape count -- i.e. the real number of
    # convex pieces a body's collision mesh got decomposed into (NOT the raw USD mesh-prim count,
    # which only reflects the un-cooked authored geometry, and NOT ContactSensor's `filter_count`
    # either -- that's just "how many filter PRIMS matched" (1, the whole Object prim), since
    # PhysX aggregates all of a rigid body's convex sub-shapes into one filter slot regardless of
    # how many there are).
    print(f"[INFO] Object collision shapes (convex pieces after PhysX cooking): "
          f"{env.scene['aff_object'].root_physx_view.max_shapes}")
    print(f"[INFO] Robot collision shapes, total across all links (convex pieces after PhysX "
          f"cooking): {env.scene['robot'].root_physx_view.max_shapes}")
    print("[INFO] Robot collision shapes per tracked link:")
    for link_name, sensor in contact_logger.contact_sensors.items():
        print(f"    {link_name}: {sensor.body_physx_view.max_shapes}")

    dt = env.physics_dt
    timestep = 0
    max_steps = 100000

    # How often (in env.step() calls) each still-alive env's arm gets a fresh random pool pose.
    RETARGET_STEPS = max(1, int(round(args_cli.retarget_interval_s / env.step_dt)))
    print(f"[INFO] Retargeting every {RETARGET_STEPS} steps (~{args_cli.retarget_interval_s}s).")

    print(f"[INFO] Simulation started, will run until {args_cli.contacts_to_generate} contacts are generated or {max_steps} steps")
    actions = torch.zeros((env.num_envs, 10), device=env.device)

    # Print Isaac Lab Joint Names
    print("--- Isaac Lab Joint Names ---")
    joint_names = env.scene["robot"].data.joint_names
    for i, name in enumerate(joint_names):
        print(f"Index {i}: {name}")

    # cuRobo's joint pool is ordered [panda_joint1 ... panda_joint7], but Isaac Lab's
    # joint_position tensor uses a different (interleaved) order — arm joints are scattered
    # among the base joints. Build the index map so we can scatter the 7 arm angles into the
    # correct joint_position columns.
    ARM_JOINT_ORDER = ["panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4",
                       "panda_joint5", "panda_joint6", "panda_joint7"]
    ARM_JOINT_IDX = torch.tensor(
        [joint_names.index(n) for n in ARM_JOINT_ORDER], device=env.device
    )
    print(f"[INFO] Arm joint indices (cuRobo->IsaacLab): {ARM_JOINT_IDX.tolist()}")
    print(f"[INFO] Arm joint names at those indices: {[joint_names[i] for i in ARM_JOINT_IDX.tolist()]}")

    envs_to_reset = torch.zeros((env.num_envs, 1), device=env.device, dtype=torch.bool)
    env_ticker = torch.zeros((env.num_envs, 1))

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

    # RANDOM_JOINT_POOL / POOL_SIZE: precomputed earlier, before `env` was created (and cuRobo's
    # RobotWorld freed right after) -- see the cuRobo block near the top of main() for why.

    # ── Kinematic reach envelope: bound how far the object may spawn from the robot's root by
    # the ARM's OWN, direction-dependent reach, not an isotropic constant. Deterministic sweep
    # (see compute_reach_envelope()): panda_joint1 (base yaw) swept through its full range,
    # panda_joint2 (shoulder) pinned at +90 deg, every other joint at 0 (each clamped to its own
    # limits) -- i.e. the arm held straight out and rotated through every azimuth -- with the
    # reach limit measured at the end effector (panda_hand). Replaces an earlier version that
    # empirically swept RANDOM_JOINT_POOL samples instead. The base OBB (robot_obb) remains the
    # LOWER bound -- generate_touching_poses() below still starts every placement exactly
    # touching it, spawn_gap/reach only caps how far OUTWARD it may additionally land.
    body_names = env.scene["robot"].data.body_names
    EE_LINK = "panda_hand"
    if EE_LINK not in body_names:
        raise RuntimeError(f"[ERROR] compute_reach_envelope: end-effector link '{EE_LINK}' not found in robot body_names.")
    ee_body_idx = body_names.index(EE_LINK)
    arm_pos_limits = env.scene["robot"].data.soft_joint_pos_limits[0, ARM_JOINT_IDX, :]

    print(f"[INFO] Sweeping kinematic arm-reach envelope (panda_joint1 full range, {env.num_envs} probes/batch)...")
    reach_angles, reach_radii = compute_reach_envelope(
        env, env.scene["robot"], ARM_JOINT_IDX, arm_pos_limits, ee_body_idx
    )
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
            print(f"[WARNING] --spawn_gap={args_cli.spawn_gap:.3f}m exceeds the arm's farthest kinematic reach "
                  f"in any direction ({reach_radii.max():.3f}m); clamping to it. The per-direction envelope above "
                  f"still applies underneath this, so most directions are capped well below this value anyway.")
    print(f"[INFO] Effective spawn_gap: {spawn_gap:.3f}m (per-direction reach envelope applies on top of this)")

    if args_cli.spawn_area_jpg:
        # Real end-effector FK for the actual RANDOM_JOINT_POOL configs (not the idealized
        # straight-arm sweep reach_angles/reach_radii come from), so the jpg shows where the
        # play loop's sampled joint angles actually put the hand.
        print(f"[INFO] Computing end-effector positions for {POOL_SIZE} sampled joint-pool configs "
              f"(for the spawn-area jpg)...")
        pool_ee_xy = compute_pool_ee_positions(env, env.scene["robot"], ARM_JOINT_IDX, RANDOM_JOINT_POOL, ee_body_idx)
        save_spawn_area_jpg(env, robot_obb, obj_obb, spawn_gap, reach_angles, reach_radii,
                             args_cli.spawn_area_jpg, ee_xy=pool_ee_xy)

    total_contacts = 0

    # Every env is already running its first episode from env creation (unlike play_Anymal.py /
    # play_H1_IKPO.py, RF has no explicit initial close-spawn -- an env's first REAL near-object
    # episode only starts at its first reset below, either via contact or the MAX_EPISODE_DURATION
    # ticker timeout); each subsequent reset starts a fresh one. Logged to metadata.csv so a run's
    # contact YIELD (contacts / episode) is comparable across runs/robots.
    total_episodes = env.num_envs

    # random_arm_target is the arm's sole action target; it's set from RANDOM_JOINT_POOL at every
    # reset (spawn config also drawn from the pool, independently, so the arm actually moves from
    # spawn -> target under PD control right away) and re-drawn periodically thereafter.
    random_arm_target = torch.zeros((env.num_envs, 7), device=env.device)

    # ── Random base drive (--base_random_prob) ────────────────────────────────────────────────
    # The arm reaches the object first in nearly every episode, so without this the dataset ends
    # up with essentially no contacts on the mobile base itself. See roll_base_random_drive().
    BASE_RANDOM_CONE_HALF_RAD = min(math.radians(args_cli.base_random_cone_deg) / 2.0, math.pi)
    # Arm pose held during a base-drive window, so the base -- not the still-flailing arm --
    # is what reaches the object first. None = keep the random pool target.
    TUCK_ARM_TARGET = (
        env.scene["robot"].data.default_joint_pos[0, ARM_JOINT_IDX].clone()
        if args_cli.base_random_tuck_arm else None
    )
    # Which envs are mid-window; a window runs until that env's next retarget or reset.
    base_random_active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    total_base_drives = 0
    if args_cli.base_random_prob > 0.0:
        print(f"[INFO] Random base drive: p={args_cli.base_random_prob} per reset/retarget, "
              f"speed<={args_cli.base_random_speed} m/s, heading cone={args_cli.base_random_cone_deg} deg"
              f"{', arm tucked during the window' if TUCK_ARM_TARGET is not None else ''}.")

    # Tails this process's own Kit log for the GPU narrow-phase corruption PhysX emits when a
    # contact/patch buffer overflows ("Scene state is corrupted" / "fail to launch kernel").
    # PhysX keeps emitting garbage contacts on later steps once that fires, and parse_log.py
    # discards them anyway (PHYSX_ERROR_WINDOW_MS), so there is nothing to gain by running the
    # sim out to max_steps/contacts_to_generate past that point.
    corruption_watch = mdp.PhysxCorruptionWatch()

    # ── Transparent-background capture rig (no-op without --record) ───────────
    # Matte ground + per-env cameras parked in each env's OBJECT frame. Everything else --
    # arm/base commands, contact logging, resets -- is unchanged by it.
    capture = matte_capture.MatteCapture(env, args_cli, obj_obb, tag="rf_random_joint_vel")
    capture.place_cameras()
    # Render settings get partially reset while the renderer initialises, so re-assert them
    # once the first frames have been pumped.
    capture.apply_render_settings()
    # Set once --max_frames worth of footage has been captured (never, without --record).
    capture_done = False
    # Unlike Anymal/H1/Jackal, RF has no initial close-spawn: every env's first episode starts
    # from the env cfg's default object pose, not a near-robot one. Filming that would waste the
    # opening seconds (up to MAX_EPISODE_DURATION) on a robot flailing at nothing, so a capture
    # run respawns every env on the first loop iteration instead.
    force_initial_respawn = capture.enabled

    try:
        # 1. Track previous contacts for delta updates
        last_updated_contacts = 0

        # 2. Set total to the target number of contacts, and change the unit name
        with tqdm(total=args_cli.contacts_to_generate, desc="Gathering Contacts", unit="contact", maxinterval=10.0) as pbar:

            # 6. Simulation Loop
            while (simulation_app.is_running() and timestep < max_steps
                   and total_contacts < args_cli.contacts_to_generate and corruption_watch.ok()
                   and not capture_done):
                with torch.no_grad():

                    # ── BLOCK 1: RESET & FRESH RANDOM POSE ───────────────────────────
                    envs_to_reset, envs_with_all_nan, envs_logged = contact_logger.step()

                    # Which body parts the logged contacts were made with (only needed to sort the
                    # capture into per-part clips). Read NOW, before reset_idx() wipes the history.
                    contact_parts = matte_capture.contact_parts_from_logger(capture, contact_logger, envs_logged)

                    # Count envs_logged (a CONTACTLOG line actually written), not envs_to_reset:
                    # with --spawn_guard_steps > 0 (this script's default is 12), envs_to_reset
                    # also includes spawn-guard terminations -- envs reset because they spawned
                    # already touching, which get reset WITHOUT a CONTACTLOG line ever being
                    # written (see ContactLogger.step()/the spawn-contact guard comment there).
                    # Summing envs_to_reset here over-counted "contacts gathered" by exactly that
                    # many, so the run stopped ~10% short of contacts_to_generate real entries on
                    # disk (e.g. 100051 counted vs 90206 actually parsed from the log).
                    contacts_this_step = envs_logged.squeeze().sum().item()
                    total_contacts += contacts_this_step
                    if contacts_this_step > 0:
                        pbar.update(contacts_this_step)

                    timed_out = (env_ticker.flatten() > MAX_EPISODE_DURATION / env.physics_dt).to(env.device)
                    envs_to_reset[timed_out] = True
                    if force_initial_respawn:
                        envs_to_reset[:] = True

                    # Envs due for a mid-episode retarget (see RETARGET_STEPS above), computed
                    # from the ticker BEFORE this step's reset/increment so it reflects steps
                    # elapsed since each env's last reset or retarget.
                    due_for_retarget = (
                        (env_ticker.flatten().long() % RETARGET_STEPS == 0) & (env_ticker.flatten() > 0)
                    ).to(env.device)

                    if envs_to_reset.any():
                        reset_ids = envs_to_reset.squeeze().nonzero(as_tuple=True)[0]
                        num_resets = len(reset_ids)
                        total_episodes += num_resets
                        # Resetting envs get a fresh pool draw below, not the periodic one.
                        due_for_retarget[reset_ids] = False

                        # File each ending episode's frames before the respawn: contact clips go to
                        # contacts/<body_part>/, the rest are dropped (or kept with --keep_no_contact).
                        if capture.enabled and capture.sort_by_contact:
                            reasons = {i: ("initial_spawn" if force_initial_respawn else
                                           "timeout" if bool(timed_out[i]) else "spawn_guard")
                                       for i in reset_ids.tolist() if i not in contact_parts}
                            capture.end_episodes(reset_ids, contact_parts, reasons)

                        # Zero out actions for resetting envs
                        actions[reset_ids] = torch.zeros(10, device=env.device)

                        default_root  = env.scene["robot"].data.default_root_state[reset_ids].clone()
                        default_joints = env.scene["robot"].data.default_joint_pos[reset_ids].clone()

                        # Base root pose: this [0.707,-0.707,0,0] / z=0.609 / x=0.3 is the
                        # robot's true upright rest pose (the rotated articulation root frame).
                        # default_root[:, 3:7] = torch.tensor([0.707, -0.707, 0.0, 0.0], device=env.device)
                        # default_root[:, 0]   = 0.3
                        # default_root[:, 2]   = 0.609206

                        # With --record, spawns that would hide the robot behind the object from
                        # the camera are redrawn (a plain single draw otherwise).
                        obj_reset_poses = capture.sample_visible_spawns(
                            lambda idx: generate_touching_poses(
                                env, robot_obb, obj_obb, len(idx),
                                reach_angles=reach_angles, reach_radii=reach_radii, spawn_gap=spawn_gap,
                            ),
                            num_resets, default_root[:, :2],
                        )

                        # Spawn the arm at a random pool pose, and immediately pick a DIFFERENT
                        # random pool pose as the action target, so PD control drives real motion
                        # from spawn -> target right after reset instead of teleporting to a
                        # static hold. `target_idx` is restricted to pool entries whose first two
                        # joints already point (within --arm_direction_slice_deg) toward the
                        # freshly-sampled object pose -- `obj_reset_poses` is already in
                        # robot-root-local x/y (see generate_touching_poses()), the SAME frame
                        # POOL_DIR_ANGLES was computed in, so its direction is a plain atan2, no
                        # extra transform needed. `spawn_idx` stays an unconstrained draw -- it's
                        # just the starting pose the arm is teleported to, not something being
                        # aimed anywhere.
                        spawn_idx  = torch.randint(0, POOL_SIZE, (num_resets,), device=env.device)
                        target_dir_angles = torch.atan2(obj_reset_poses[:, 1], obj_reset_poses[:, 0])
                        target_idx = sample_pool_idx_towards_direction(
                            POOL_DIR_EXT_ANGLES, POOL_DIR_EXT_IDX, POOL_SIZE,
                            target_dir_angles, arm_direction_half_slice_rad
                        )
                        init_joints = torch.zeros_like(default_joints)
                        init_joints[:, ARM_JOINT_IDX] = RANDOM_JOINT_POOL[spawn_idx]
                        random_arm_target[reset_ids] = RANDOM_JOINT_POOL[target_idx]

                        # Small chance this fresh episode also drives its base off in a random
                        # direction (target_dir_angles is already the robot-local heading to the
                        # object, the frame the base velocity command lives in).
                        total_base_drives += roll_base_random_drive(
                            reset_ids, target_dir_angles, actions, base_random_active,
                            random_arm_target, TUCK_ARM_TARGET, args_cli.base_random_prob,
                            args_cli.base_random_speed, BASE_RANDOM_CONE_HALF_RAD,
                        )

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
                        # Object teleported: re-park those envs' cameras in its new frame.
                        capture.place_cameras(reset_ids)
                        force_initial_respawn = False
                        # update_markers(env, obj_marker, robot_marker, robot_scale, obj_scale)

                        # Clean up ticker
                        env_ticker.masked_fill_(envs_to_reset.cpu().view(-1, 1), 0)
                        envs_to_reset[:] = False

                    # ── MID-EPISODE RETARGET ──────────────────────────────────────────
                    # Envs that haven't reset this step but are due (every RETARGET_STEPS) get a
                    # fresh random pool pose too, so a single episode sweeps through several
                    # random, self-collision-free poses instead of holding the first one -- again
                    # restricted to pool entries pointing toward the object (see reset block
                    # above), recomputed from the LIVE object/robot poses this time (not
                    # obj_reset_poses, which is stale by now) via the same world-frame ->
                    # robot-local quat_apply_inverse() the base-approach block below uses.
                    if due_for_retarget.any():
                        retarget_ids = due_for_retarget.nonzero(as_tuple=True)[0]
                        obj_pos_w    = env.scene["aff_object"].data.root_pos_w[retarget_ids]
                        robot_pos_w  = env.scene["robot"].data.root_pos_w[retarget_ids]
                        robot_quat_w = env.scene["robot"].data.root_quat_w[retarget_ids]
                        dir_w = obj_pos_w - robot_pos_w
                        dir_w[:, 2] = 0.0
                        dir_b = math_utils.quat_apply_inverse(robot_quat_w, dir_w)
                        retarget_dir_angles = torch.atan2(dir_b[:, 1], dir_b[:, 0])
                        retarget_pool_idx = sample_pool_idx_towards_direction(
                            POOL_DIR_EXT_ANGLES, POOL_DIR_EXT_IDX, POOL_SIZE,
                            retarget_dir_angles, arm_direction_half_slice_rad
                        )
                        random_arm_target[retarget_ids] = RANDOM_JOINT_POOL[retarget_pool_idx]

                        # Same roll as at reset, ending any window that started at the previous
                        # retarget (see roll_base_random_drive()).
                        total_base_drives += roll_base_random_drive(
                            retarget_ids, retarget_dir_angles, actions, base_random_active,
                            random_arm_target, TUCK_ARM_TARGET, args_cli.base_random_prob,
                            args_cli.base_random_speed, BASE_RANDOM_CONE_HALF_RAD,
                        )

                    # ── ARM TARGET ──────────────────────────────────────────────────
                    actions[:, :7] = random_arm_target

                    # Start moving the robot base towards the object if no contact after 3 s
                    base_actions_is_zero = torch.all(actions[:, 7:10] == 0, dim=1)

                    envs_to_move = (
                        envs_with_all_nan.squeeze() &
                        (env_ticker.flatten() > 10.0 / env.physics_dt).to(env.device) &
                        base_actions_is_zero &
                        ~base_random_active            # leave a random-drive window alone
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

                    env_ticker[:] += 1
                    timestep += 1

                    # Render + write this step's frames (on the capture cadence); any respawn above
                    # already re-parked its camera.
                    capture_done = capture.maybe_capture()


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
    capture.close()
    env.close()

    # 8. PARSE CONTACT LOG STUFF (Kept exactly as requested)
    if args_cli.record:
        # A capture run films a hand-picked object; folding it into contact_data/ would skew the
        # dataset's per-object sample. Skip the parse handoff entirely.
        print("[INFO] --record: skipping the contact-log parse handoff (capture run, not a "
              "data-gathering run).")
        return
    print("[INFO] Simulation finished. Parsing logs...")
    print(f"[INFO] Ran {total_episodes} episodes total.")
    if args_cli.base_random_prob > 0.0:
        print(f"[INFO] Started {total_base_drives} random base-drive windows "
              f"(--base_random_prob={args_cli.base_random_prob}).")
    log_dir = str(cfg["kit_log_dir"])
    try:
        # Ask Kit which log file THIS process is writing instead of scraping the shared log
        # dir for the newest file -- that scrape stole another run's log whenever two
        # simulations overlapped (see pipeline/contact_loop.py --num_workers).
        log_file_path = mdp.resolve_kit_log_file(log_dir)
        print(f"[INFO] Using log file: {log_file_path}")

        # Hand off to a background subprocess (see pipeline/contact_loop.py) instead of parsing
        # here, so the next simulation run can start without waiting on this log's parse.
        mdp.stage_log_for_background_parse(log_file_path, timestep, args_cli.num_envs, num_episodes=total_episodes)
    except Exception as e:
        print(f"[ERROR] Could not locate or process log file in {log_dir}: {e}")

if __name__ == "__main__":
    main()
    simulation_app.close()
