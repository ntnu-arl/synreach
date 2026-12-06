# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Command to run play mode and gather contacts:

python scripts/random_joint_vel/play_Anymal.py --resume --num_envs=64 --headless --task=Isaac-AnymalC-ContactSampler-Play-v0 --contacts_to_generate=5000
"""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(_p for _p in _pl.Path(__file__).resolve().parents if (_p / "project_config.json").exists())))
from synreach_config import cfg
import math

import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.assets import RigidObjectCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

from .sensors.imu import ImuCfg
from isaaclab.sensors import ContactSensorCfg

from . import mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.anymal_d.flat_env_cfg import AnymalDFlatEnvCfg

LOW_LEVEL_ENV_CFG = AnymalDFlatEnvCfg()

USD_path_object = str(cfg["objects_root"] / "affogato_data/f0f438adb40a431d97e2891adcfb4ad8/f0f438adb40a431d97e2891adcfb4ad8.usd")


@configclass
class EventCfg:
    """Configuration for events."""

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.8, -0.8), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.0, 0.0),
                "y": (-0.0, 0.0),
                "z": (-0.0, 0.0),
                "roll": (-0.0, 0.0),
                "pitch": (-0.0, 0.0),
                "yaw": (-0.0, 0.0),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.5, 1.5),
            "velocity_range": (0.0, 0.0),
        },
    )


@configclass
class ActionsCfg:
    """Action terms for the MDP."""

    pre_trained_policy_action: mdp.PreTrainedPolicyActionCfg = mdp.PreTrainedPolicyActionCfg(
        asset_name="robot",
        policy_path=f"{ISAACLAB_NUCLEUS_DIR}/Policies/ANYmal-C/Blind/policy.pt",
        low_level_decimation=4,
        low_level_actions=LOW_LEVEL_ENV_CFG.actions.joint_pos,
        low_level_observations=LOW_LEVEL_ENV_CFG.observations.policy,
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        pose_command = ObsTerm(func=mdp.generated_commands, params={"command_name": "pose_command"})

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-400.0)
    position_tracking = RewTerm(
        func=mdp.position_command_error_tanh,
        weight=0.5,
        params={"std": 2.0, "command_name": "pose_command"},
    )
    position_tracking_fine_grained = RewTerm(
        func=mdp.position_command_error_tanh,
        weight=0.5,
        params={"std": 0.2, "command_name": "pose_command"},
    )
    orientation_tracking = RewTerm(
        func=mdp.heading_command_error_abs,
        weight=-0.2,
        params={"command_name": "pose_command"},
    )


@configclass
class CommandsCfg:
    """Command terms for the MDP."""

    pose_command = mdp.UniformPose2dCommandCfg(
        asset_name="robot",
        simple_heading=False,
        resampling_time_range=(4.0, 4.0),  # episode_length_s derives from this; 4s = 20 env steps (@0.2s/step)
        debug_vis=True,
        ranges=mdp.UniformPose2dCommandCfg.Ranges(pos_x=(-3, 3), pos_y=(-3, 3), heading=(-math.pi, math.pi)),
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact_filtered,
        params={"sensor_cfg": "objsensor_base", "threshold": 1.0},
    )


@configclass
class NavigationEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the navigation environment."""

    usd_path: str = None
    scene: SceneEntityCfg = LOW_LEVEL_ENV_CFG.scene
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        """Post initialization."""
        self.scene.env_spacing = 2.5
        self.scene.robot.init_state.pos = (0.0, -0.8, 0.5)
        self.scene.robot.usd_path = str(cfg["robots_root"] / "Collected_anymal_c/anymal_c.cfg")

        self.sim.dt = LOW_LEVEL_ENV_CFG.sim.dt
        self.sim.render_interval = LOW_LEVEL_ENV_CFG.decimation

        self.decimation = LOW_LEVEL_ENV_CFG.decimation * 5
        self.episode_length_s = self.commands.pose_command.resampling_time_range[1]

        if self.scene.height_scanner is not None:
            self.scene.height_scanner.update_period = (
                self.actions.pre_trained_policy_action.low_level_decimation * self.sim.dt
            )
        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt


class NavigationEnvCfg_PLAY(NavigationEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.usd_path:
            self.usd_path = USD_path_object

        # Lowered from 1024*1024*8 (~8.4M, 51x Isaac Lab's own default of 5*2**15) /
        # 16*1024*1024*2 (~33.5M, 2x the default 2**24) -- both were massively oversized for a
        # debug/small-num_envs run and were the dominant GPU-memory allocation at env
        # construction (fixed-size PhysX preallocations, mostly independent of num_envs). If
        # this starts tripping PhysxCorruptionWatch ("Scene state is corrupted" / "fail to
        # launch kernel" -- a real patch/contact buffer overflow, not a false alarm) at your
        # actual num_envs/contact rate, bump gpu_max_rigid_patch_count back up first; it's the
        # more likely of the two to run out.
        self.sim.physx.gpu_max_rigid_patch_count = 1024 * 1024 * 2
        self.sim.physx.gpu_temp_buffer_capacity = 16 * 1024 * 1024

        self.link_list = ["LF_HIP", "LF_THIGH", "LF_SHANK", "LF_FOOT",
                          "LH_HIP", "LH_THIGH", "LH_SHANK", "LH_FOOT",
                          "RF_HIP", "RF_THIGH", "RF_SHANK", "RF_FOOT",
                          "RH_HIP", "RH_THIGH", "RH_SHANK", "RH_FOOT",
                          "base"]

        for link in self.link_list:
            sensor_name = f"objsensor_{link}"
            prim_path = "{ENV_REGEX_NS}/Robot/" + f"{link}"
            setattr(self.scene, sensor_name, ContactSensorCfg(
                prim_path=prim_path,
                update_period=0.0,
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
                track_contact_points=True,
                max_contact_data_count_per_prim=128,
            ))

        self.scene.aff_object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            spawn=sim_utils.UsdFileCfg(
                usd_path=self.usd_path,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=True, kinematic_enabled=False),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.005)),
            usd_path=self.usd_path
        )

        self.scene.object_IMU = ImuCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            update_period=0.0,
            gravity_bias=(0.0, 0.0, 0.0)
        )

        self.scene.robot_IMU = ImuCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base",
            update_period=0.0,
            gravity_bias=(0.0, 0.0, 0.0)
        )

        # self.terminations.after_contact = DoneTerm(
        #     func=mdp.log_contact_data
        # )
        self.terminations.no_contact_near_goal = DoneTerm(
            func=mdp.no_contact_near_goal,
            params={"command_name": "pose_command", "distance_threshold": 0.1},
        )

        # self.events.reset_object = EventTerm(
        #     func=mdp.reset_root_state_uniform,
        #     mode="reset",
        #     params={
        #         "asset_cfg": SceneEntityCfg("aff_object"),
        #         "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (-3.14, 3.14)},
        #         "velocity_range": {
        #             "x": (0.0, 0.0),
        #             "y": (0.0, 0.0),
        #             "z": (0.0, 0.0),
        #             "roll": (0.0, 0.0),
        #             "pitch": (0.0, 0.0),
        #             "yaw": (0.0, 0.0),
        #         },
        #     },
        # )

        self.scene.terrain.physics_material.static_friction = 1.0
        self.scene.terrain.physics_material.dynamic_friction = 1.0

        self.commands.pose_command.ranges = mdp.UniformPose2dCommandCfg.Ranges(
            pos_x=(0.0, 0.0), pos_y=(1.0, 1.0), heading=(-math.pi, math.pi)
        )

        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
