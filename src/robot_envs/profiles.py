"""Robot embodiment profiles for multi-robot PickCube sim2sim.

A profile captures the small set of per-robot constants needed to run the same
66-d / 8-d PickCube interface (7 arm joints + 2 gripper finger joints + box):
observation/action indices, gripper ctrl conventions, IK keyframe, reset
distribution, and contact geom names.  Default profile is the MuJoCo
Playground Panda PickCube used throughout the main agent experiments.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class RobotProfile:
    name: str
    xml_path: Path
    arm_joints: Tuple[str, ...]
    finger_joints: Tuple[str, ...]
    gripper_site: str = "gripper"
    obj_body: str = "box"
    base_body: str = "link0"
    ik_keyframe: str = "pickup"
    make_base_env: Optional[Callable[[], object]] = None
    gripper_open_ctrl: float = 0.04
    gripper_closed_ctrl: float = 0.0
    gripper_action_scale: float = 0.04
    gripper_ctrl_scale: float = 1.0  # obs last entry uses ctrl / scale - finger_qpos
    action_scale: float = 0.04
    gripper_ctrl_max: float = 0.04
    finger_pad_geoms: Tuple[str, ...] = ("left_finger_pad", "right_finger_pad")
    floor_sensor_geoms: Tuple[str, ...] = ("left_finger_pad", "right_finger_pad", "hand_capsule")
    box_reset_xy: float = 0.2
    target_reset_xy: float = 0.2
    target_reset_z: Tuple[float, float] = (0.2, 0.4)
    canonical_box_x: float = 0.55
    canonical_target: Tuple[float, float, float] = (0.60, 0.10, 0.25)
    probe_box_x: float = 0.70
    probe_workspace_x: Tuple[float, float] = (0.25, 0.77)
    probe_workspace_y: Tuple[float, float] = (-0.32, 0.32)
    supports_mount_adaptation: bool = True

    def make_env(self):
        if self.make_base_env is None:
            raise RuntimeError(f"profile {self.name} has no base env factory")
        return self.make_base_env()


def _panda_profile() -> RobotProfile:
    from native_env import ARM_JOINTS as P_ARM, FINGER_JOINTS as P_FING, NativePandaPickCube, default_xml_path

    return RobotProfile(
        name="panda",
        xml_path=default_xml_path(),
        arm_joints=tuple(P_ARM),
        finger_joints=tuple(P_FING),
        gripper_site="gripper",
        obj_body="box",
        base_body="link0",
        ik_keyframe="pickup",
        make_base_env=NativePandaPickCube,
        gripper_open_ctrl=0.04,
        gripper_closed_ctrl=0.0,
        gripper_action_scale=0.04,
        gripper_ctrl_scale=1.0,
        gripper_ctrl_max=0.04,
        finger_pad_geoms=("left_finger_pad", "right_finger_pad"),
        floor_sensor_geoms=("left_finger_pad", "right_finger_pad", "hand_capsule"),
        box_reset_xy=0.2,
        target_reset_xy=0.2,
        target_reset_z=(0.2, 0.4),
        canonical_box_x=0.55,
        canonical_target=(0.60, 0.10, 0.25),
        probe_box_x=0.70,
        probe_workspace_x=(0.25, 0.77),
        probe_workspace_y=(-0.32, 0.32),
        supports_mount_adaptation=True,
    )


def _xarm7_profile() -> RobotProfile:
    from robot_envs.xarm7_native import NativeXArmPickCube
    from robot_envs.xarm7_pick import ARM_JOINTS as X_ARM, DRIVER_JOINTS as X_DRV, TASK_XML

    return RobotProfile(
        name="xarm7",
        xml_path=Path(TASK_XML),
        arm_joints=tuple(X_ARM),
        finger_joints=tuple(X_DRV),
        gripper_site="gripper",
        obj_body="box",
        base_body="link_base",
        ik_keyframe="home",
        make_base_env=NativeXArmPickCube,
        gripper_open_ctrl=0.0,
        gripper_closed_ctrl=255.0,
        gripper_action_scale=40.0,
        gripper_ctrl_scale=300.0,
        gripper_ctrl_max=255.0,
        action_scale=0.04,
        finger_pad_geoms=(
            "left_finger_pad_1", "left_finger_pad_2",
            "right_finger_pad_1", "right_finger_pad_2",
        ),
        floor_sensor_geoms=(),
        box_reset_xy=0.15,
        target_reset_xy=0.15,
        target_reset_z=(0.18, 0.32),
        canonical_box_x=0.50,
        canonical_target=(0.52, 0.08, 0.25),
        probe_box_x=0.65,
        probe_workspace_x=(0.20, 0.72),
        probe_workspace_y=(-0.28, 0.28),
        supports_mount_adaptation=False,
    )


_PROFILES: Dict[str, RobotProfile] = {}


def _generic_arm_profile(name: str, xml_rel: str, arm_joints, base_body: str) -> RobotProfile:
    from functools import partial
    from robot_envs.robot_native import NativeXArmPickCube
    from robot_envs.xarm7_pick import DRIVER_JOINTS as X_DRV

    prof = RobotProfile(
        name=name,
        xml_path=ROOT / "third_party" / "mujoco_menagerie" / xml_rel,
        arm_joints=tuple(arm_joints),
        finger_joints=tuple(X_DRV),
        gripper_site="gripper",
        obj_body="box",
        base_body=base_body,
        ik_keyframe="home",
        gripper_open_ctrl=0.0,
        gripper_closed_ctrl=255.0,
        gripper_action_scale=40.0,
        gripper_ctrl_scale=300.0,
        gripper_ctrl_max=255.0,
        action_scale=0.04,
        finger_pad_geoms=(
            "left_finger_pad_1", "left_finger_pad_2",
            "right_finger_pad_1", "right_finger_pad_2",
        ),
        floor_sensor_geoms=(),
        box_reset_xy=0.15,
        target_reset_xy=0.15,
        target_reset_z=(0.18, 0.32),
        canonical_box_x=0.50,
        canonical_target=(0.52, 0.08, 0.25),
        probe_box_x=0.65,
        probe_workspace_x=(0.20, 0.72),
        probe_workspace_y=(-0.28, 0.28),
        supports_mount_adaptation=False,
    )
    # bind the native env factory with the profile filled in
    def _factory():
        return NativeXArmPickCube(robot_profile=prof)
    prof.make_base_env = _factory
    return prof


_GENERIC_DEFS = {
    "kinova_gen3": ("kinova_gen3/gen3_pickcube.xml", [f"joint_{i}" for i in range(1, 8)], "base_link"),
    "kuka_iiwa_14": ("kuka_iiwa_14/iiwa14_pickcube.xml", [f"joint{i}" for i in range(1, 8)], "base"),
    "flexiv_rizon4": ("flexiv_rizon4/rizon4_pickcube.xml", [f"joint{i}" for i in range(1, 8)], "base"),
    "franka_fr3": ("franka_fr3/fr3_pickcube.xml", [f"fr3_joint{i}" for i in range(1, 8)], "base"),
    "unitree_g1": ("unitree_g1/g1_pickcube.xml", [
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint", "right_elbow_joint",
        "right_wrist_roll_joint", "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ], "torso_link"),
}



def get_profile(name: str = "panda") -> RobotProfile:
    key = str(name or "panda").lower()
    # Friendly aliases
    aliases = {
        "franka": "panda", "panda_pickcube": "panda",
        "xarm": "xarm7", "ufactory_xarm7": "xarm7",
        "kinova": "kinova_gen3", "gen3": "kinova_gen3",
        "iiwa": "kuka_iiwa_14", "kuka": "kuka_iiwa_14",
        "rizon": "flexiv_rizon4", "rizon4": "flexiv_rizon4",
        "fr3": "franka_fr3", "franka_fr3": "franka_fr3",
        "g1": "unitree_g1", "unitree_g1": "unitree_g1",
    }
    key = aliases.get(key, key)
    if key not in _PROFILES:
        if key == "panda":
            _PROFILES[key] = _panda_profile()
        elif key == "xarm7":
            _PROFILES[key] = _xarm7_profile()
        elif key in _GENERIC_DEFS:
            rel, arms, base_body = _GENERIC_DEFS[key]
            prof = _generic_arm_profile(key, rel, arms, base_body)
            if key == "unitree_g1":
                prof.box_reset_xy = 0.08
                prof.target_reset_xy = 0.08
                prof.target_reset_z = (0.12, 0.22)
                prof.canonical_box_x = 0.35
                prof.canonical_target = (0.37, 0.06, 0.18)
                prof.probe_box_x = 0.50
                prof.probe_workspace_x = (0.05, 0.58)
                prof.probe_workspace_y = (-0.22, 0.22)
            _PROFILES[key] = prof
        else:
            raise KeyError(f"unknown robot profile: {name}")
    return _PROFILES[key]


def register_profile(profile: RobotProfile) -> RobotProfile:
    _PROFILES[profile.name] = profile
    return profile


def sample_episode_for_profile(rng: np.random.Generator, init_obj_pos: np.ndarray,
                               profile: Optional[RobotProfile] = None):
    """Profile-matched reset sampler (defaults to PandaPickCube ranges)."""
    if profile is None:
        profile = get_profile("panda")
    xy = float(profile.box_reset_xy)
    txy = float(profile.target_reset_xy)
    tz0, tz1 = profile.target_reset_z
    box_pos = init_obj_pos + rng.uniform([-xy, -xy, 0.0], [xy, xy, 0.0])
    target_pos = init_obj_pos + rng.uniform(
        [-txy, -txy, tz0], [txy, txy, tz1]
    )
    return box_pos, target_pos
