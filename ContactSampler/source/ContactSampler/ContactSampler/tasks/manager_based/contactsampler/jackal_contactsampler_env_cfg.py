# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Contact-sampling environment for the Clearpath Jackal, cloned from
``ridgebackfranka_contactsampler_env_cfg.py``.

Scene, events, terminations, contact sensors and the object IMU are the same as the
Ridgeback-Franka setup. Two things necessarily differ, because the Jackal is a bare mobile base:

* **Actions.** The Ridgeback exposes a holonomic base through three dummy joints
  (prismatic x/y + revolute z) plus seven Franka arm joints, i.e. a 10-dim action. The Jackal
  has only four real wheel joints, so the action is 4-dim skid-steer wheel velocity
  ``[front_left, front_right, rear_left, rear_right]`` (see ``play_Jackal.py`` for the
  (v, omega) -> wheel-velocity conversion). There is no arm, so no IK action term and no
  ``panda_link0`` FrameTransformer.
* **link_list.** Contacts are logged on the chassis and the four wheels rather than on the
  arm chain.
"""

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(_p for _p in _pl.Path(__file__).resolve().parents if (_p / "project_config.json").exists())))
from synreach_config import cfg
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedEnvCfg
from isaaclab.envs.mdp import JointVelocityActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from .jackal import JACKAL_CFG, JACKAL_USD_PATH
from .sensors.imu import ImuCfg
from . import mdp

USD_PATH_OBJECT = str(cfg["objects_root"] / "Assets/ArchVis/Residential/Furniture/DiningSets/DesPeres/DesPeres_Chair.usd")

##
# Scene definition
##


@configclass
class ContactsamplerSceneCfg(InteractiveSceneCfg):
    """Jackal + affordance object on a ground plane."""

    # ground plane
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )

    robot: ArticulationCfg = JACKAL_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    aff_object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.UsdFileCfg(
            usd_path=USD_PATH_OBJECT,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                rigid_body_enabled=True,
                kinematic_enabled=False,
                max_depenetration_velocity=1.0,
                sleep_threshold=0.005,
                stabilization_threshold=0.001,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(4.0, 0.0, 0.0)),
        usd_path=USD_PATH_OBJECT,
    )

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )


##
# MDP settings
##


@configclass
class ActionsCfg:
    """Skid-steer wheel velocity command.

    ``preserve_order=True`` pins the action columns to the order written below --
    ``[front_left, front_right, rear_left, rear_right]`` -- rather than Isaac Lab's internal
    joint ordering, so the play script can build the action tensor from the differential-drive
    solution directly.
    """

    base_velocity = JointVelocityActionCfg(
        asset_name="robot",
        joint_names=["front_left_wheel", "front_right_wheel", "rear_left_wheel", "rear_right_wheel"],
        scale=1.0,
        debug_vis=True,
        preserve_order=True,
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""



@configclass
class PolicyCfg(ObsGroup):
    """Observations for policy group."""



@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    # Empty: the play script hardcodes the actions.


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # Empty: hardcoded movement, no learning.


@configclass
class EventCfg:
    """Configuration for events."""

    # reset robot joints
    reset_robot = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
        },
    )

    # reset object root state
    reset_chair = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("aff_object"),
            "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
            },
        },
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    # (1) Time out
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


##
# Environment configuration
##


@configclass
class Jackal_ContactsamplerEnvCfg(ManagerBasedEnvCfg):
    # Scene settings
    scene: ContactsamplerSceneCfg = ContactsamplerSceneCfg(num_envs=4, env_spacing=3.0)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    # Chassis + the four wheels. ContactLogger reads this to build its objsensor_* names.
    link_list = [
        "base_link",
        "front_left_wheel_link",
        "front_right_wheel_link",
        "rear_left_wheel_link",
        "rear_right_wheel_link",
    ]
    # MDP settings
    terminations: TerminationsCfg = TerminationsCfg()
    usd_path: str = None

    # Post initialization
    def __post_init__(self) -> None:
        """Post initialization."""

        if not self.usd_path:
            self.usd_path = USD_PATH_OBJECT

        # Increase the max rigid patch count
        self.sim.physx.gpu_max_rigid_patch_count = 1024 * 1024 * 8

        # You may also need to increase the temporary buffer capacity
        self.sim.physx.gpu_temp_buffer_capacity = 16 * 1024 * 1024 * 2

        for link in self.link_list:
            sensor_name = f"objsensor_{link}"
            prim_path = "{ENV_REGEX_NS}/Robot/" + f"{link}"
            setattr(self.scene, sensor_name, ContactSensorCfg(
                prim_path=prim_path,
                update_period=0.0,
                # debug_vis=True,
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
                track_contact_points=True,
                max_contact_data_count_per_prim=128,
            ))

        # ContactLogger stamps this into every CONTACTLOG entry, and parse_log.py turns its
        # basename into the robot folder name under contact_data_root (-> ".../jackal_basic").
        # Points at the local collected USD, i.e. the file actually spawned above.
        self.scene.robot.usd_path = JACKAL_USD_PATH

        self.scene.object_IMU = ImuCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            update_period=0.0,
            # debug_vis=False,
            gravity_bias=(0.0, 0.0, 0.0),
        )

        # general settings
        self.decimation = 2
        self.episode_length_s = 5
        # viewer settings
        self.viewer.eye = (8.0, 0.0, 5.0)
        # simulation settings
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation
