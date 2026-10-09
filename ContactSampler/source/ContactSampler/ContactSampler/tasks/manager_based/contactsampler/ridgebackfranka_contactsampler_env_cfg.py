# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(next(_p for _p in _pl.Path(__file__).resolve().parents if (_p / "project_config.json").exists())))
from synreach_config import cfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.envs.mdp import JointPositionActionCfg, JointVelocityActionCfg
from isaaclab.sensors import ContactSensorCfg
from .sensors.imu import ImuCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from . import mdp

##
# Pre-defined configs
##

from isaaclab_assets.robots.ridgeback_franka import RIDGEBACK_FRANKA_PANDA_CFG

USD_PATH_OBJECT = str(cfg["objects_root"] / "Assets/ArchVis/Residential/Furniture/DiningSets/DesPeres/DesPeres_Chair.usd")
##
# Scene definition
##


@configclass
class ContactsamplerSceneCfg(InteractiveSceneCfg):
    """Configuration for a cart-pole scene."""

    # ground plane
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )

    robot: ArticulationCfg = RIDGEBACK_FRANKA_PANDA_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=RIDGEBACK_FRANKA_PANDA_CFG.spawn.replace(
            usd_path=str(cfg["robots_root"] / "Collected_ridgeback_franka/ridgeback_franka.usd"),
            activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False)
        ),
        
        # SET SPAWN POSITION HERE
        # # We replace the default init_state with a new one at (1.0, 1.0, 0.0)
        # init_state=RIDGEBACK_FRANKA_PANDA_CFG.init_state.replace(
        #     pos=(1.0, 1.0, 0.0)
        # )
)


    aff_object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.UsdFileCfg(
            usd_path=USD_PATH_OBJECT,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=True, kinematic_enabled=False, max_depenetration_velocity=1.0,sleep_threshold=0.005,
    stabilization_threshold=0.001),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(4.0, 0.0, 0.0)),
        usd_path=USD_PATH_OBJECT
    )

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )

    # --- Frame transformer for the IK of the arm ---
    panda_link0_tf = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link", # Source/Reference frame
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/panda_link0", # Target frame
                name="panda_link0",
            ),
        ],
    )

##
# MDP settings
##


@configclass
class ActionsCfg:
    # Direct control over every joint
    arm_joints = JointPositionActionCfg(
        asset_name="robot", 
        joint_names=[f"panda_joint{i+1}" for i in range(7)], 
        scale=1.0,
        use_default_offset=False, # 0.0 in action = robot's init_state
        preserve_order=True,
    )
    
    # We still need to control the base separately since IK is for the arm
    base_velocity = JointVelocityActionCfg(
        asset_name="robot",
        joint_names=["dummy_base_prismatic_x_joint", "dummy_base_prismatic_y_joint", "dummy_base_revolute_z_joint"],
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
    # We leave this empty because you are hardcoding actions in your play.py

@configclass
class RewardsCfg:
    """Reward terms for the MDP."""
    # Since you are doing hardcoded movement, we don't need any terms.
    # We just need the class to exist to satisfy the Manager.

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
        }
    )
    
    # reset chair root state
    reset_chair = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("aff_object"),
            "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0), 
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0)
            }
        }
    )

@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    # (1) Time out
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # (2) Cart out of bounds
    


##
# Environment configuration
##


@configclass
class RF_ContactsamplerEnvCfg(ManagerBasedEnvCfg):
    # Scene settings
    scene: ContactsamplerSceneCfg = ContactsamplerSceneCfg(num_envs=4, env_spacing=3.0)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    # commands: CommandsCfg = CommandsCfg()
    # rewards: RewardsCfg = RewardsCfg()
    link_list = ["base_link", "arm_mount_link", "panda_link0", "panda_link1", "panda_link2", "panda_link3", "panda_link4", "panda_link5", "panda_link6", "panda_link7", "panda_hand", "panda_leftfinger", "panda_rightfinger"]    
    # MDP settings
    # rewards: RewardsCfg = RewardsCfg()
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
            prim_path = "{ENV_REGEX_NS}/Robot/"+f"{link}"
            setattr(self.scene, sensor_name, ContactSensorCfg(
                prim_path=prim_path,
                update_period=0.0,
                # debug_vis=True,
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
                track_contact_points=True,
                max_contact_data_count_per_prim=128,
            ))

        # self.scene.aff_object = RigidObjectCfg(
        #     prim_path="{ENV_REGEX_NS}/Object",
        #     spawn=sim_utils.UsdFileCfg(
        #         usd_path=self.usd_path,
        #         rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=True, kinematic_enabled=False),
        #         # activate_contact_sensors=True,
        #         # scale=(0.01, 0.01, 0.01),
        #         collision_props=sim_utils.CollisionPropertiesCfg(
        #             collision_enabled=True
        #         ),
        #         # mass_props=sim_utils.MassPropertiesCfg(mass=5.0)
        #     ),
        #     init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
        #     usd_path=self.usd_path
        # )

        self.scene.robot.usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Robots/Clearpath/RidgebackFranka/ridgeback_franka.usd"

        self.scene.object_IMU = ImuCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            update_period=0.0,
            # debug_vis=False,
            gravity_bias=(0.0, 0.0, 0.0)
        )        

        # general settings
        self.decimation = 2
        self.episode_length_s = 5
        # viewer settings
        self.viewer.eye = (8.0, 0.0, 5.0)
        # simulation settings
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation