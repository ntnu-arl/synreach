# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Clearpath Jackal UGV: a 4-wheel skid-steer mobile base with no manipulator.

Isaac Lab ships no Jackal configuration (``isaaclab_assets.robots`` has Ridgeback but not
Jackal), so this file provides one for the local "collected" export of the Isaac Sim asset
``Isaac/4.5/Isaac/Robots/Clearpath/Jackal/jackal_basic.usd``.

Articulation structure, read straight off the USD (metersPerUnit = 1.0, default prim
``/jackal``, articulation root ``/jackal``):

* 5 rigid bodies: ``base_link`` (root) + ``{front,rear}_{left,right}_wheel_link``.
* 4 continuous revolute joints named ``{front,rear}_{left,right}_wheel``, all parented to
  ``base_link``. Each declares ``axis=X`` in its own joint frame, but ``localRot0`` is a +90 deg
  rotation about Z, so the effective spin axis is **+Y of base_link** for all four wheels
  (i.e. left and right are NOT mirrored -- the same sign of joint velocity drives every wheel
  the same way). With x-forward / y-left / z-up, positive joint velocity rolls the base forward.
* Wheel radius 0.098 m, half-track 0.187795 m, half-wheelbase 0.131 m.
* ``base_link`` footprint (visual meshes) is 0.511 m x 0.430 m, 0.370 m tall, centered on the
  root origin in x/y.

NOTE ON MASS: the USD authors an explicit 0.477 kg on each wheel but leaves ``base_link``'s
mass unauthored (``PhysicsMassAPI`` applied with no value), so PhysX derives it from the three
collision cubes at the default density -- roughly 25 kg for ~0.025 m^3 of box volume. That is
in the right ballpark for a real Jackal (~17 kg) and is left as-is; override
``base_link``'s mass explicitly if the contact forces need to match hardware.
"""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(_p for _p in _pl.Path(__file__).resolve().parents if (_p / "project_config.json").exists())))
from synreach_config import cfg
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

JACKAL_USD_PATH = str(cfg["robots_root"] / "Collected_jackal_basic/jackal_basic.usd")

# ── Drive geometry, measured from the USD (see module docstring) ──
JACKAL_WHEEL_RADIUS = 0.098
"""Wheel rolling radius [m] (collision cylinders, all four wheels)."""

JACKAL_TRACK_WIDTH = 2 * 0.187795
"""Lateral distance between the left and right wheel centers [m]."""

JACKAL_WHEELBASE = 2 * 0.131
"""Longitudinal distance between the front and rear wheel centers [m]."""

JACKAL_BASE_HEIGHT = JACKAL_WHEEL_RADIUS - 0.0345
"""Height of the base_link origin above the ground with the wheels resting on it [m].

The wheel centers sit at z = 0.0345 in the base_link frame, so the root has to be one wheel
radius above that for the tyres to touch z = 0.
"""

JACKAL_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=JACKAL_USD_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, JACKAL_BASE_HEIGHT),
        joint_pos={".*_wheel": 0.0},
        joint_vel={".*_wheel": 0.0},
    ),
    actuators={
        # Pure velocity control: stiffness 0 so the drive only ever tracks a velocity target,
        # never a wheel angle (the joints are continuous, so an angle target is meaningless).
        # The USD's own drive damping is 1e7, which makes the wheels effectively rigid; 1e3
        # with a realistic per-wheel torque ceiling lets traction, rather than the drive, be
        # the thing that limits the base -- so driving into an object pushes with a bounded
        # force instead of an unbounded one.
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=[".*_wheel"],
            effort_limit_sim=25.0,
            velocity_limit_sim=20.0,
            stiffness=0.0,
            damping=1e3,
        ),
    },
)
"""Configuration for the Clearpath Jackal skid-steer base (velocity-controlled wheels)."""
