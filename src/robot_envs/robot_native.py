"""Native MuJoCo replica of the generic multi-robot PickCube task (matches robot_pick.py)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import mujoco
import numpy as np

from native_env import quat_to_mat  # reuse wxyz->mat helper
from robot_envs.profiles import get_profile

ACTION_SCALE = 0.04
GRIPPER_ACTION_SCALE = 40.0
CTRL_DT = 0.02
SIM_DT = 0.005
N_SUBSTEPS = 4
EPISODE_LENGTH = 150
SUCCESS_THRESHOLD = 0.05
SUCCESS_THRESHOLD_TIGHT = 0.025
REWARD_SCALES = {
    "gripper_box": 1.0,
    "box_target": 10.0,
    "grasp": 3.0,
    "grip_cmd": 1.0,
    "closed_far": -0.5,
    "lift": 5.0,
    "no_floor_collision": 0.0,
    "robot_target_qpos": 0.3,
}


@dataclass
class StepResult:
    obs: np.ndarray
    reward: float
    done: bool
    metrics: Dict[str, float] = field(default_factory=dict)


class NativeXArmPickCube:
    def __init__(self, xml_path: Optional[str] = None, robot_profile=None):
        if robot_profile is None:
            robot_profile = get_profile(os.environ.get("ROBOT_PROFILE", "xarm7"))
        self.robot_profile = robot_profile
        self._arm_joints = list(robot_profile.arm_joints)
        self._drv_joints = list(robot_profile.finger_joints)
        self._gripper_site_name = robot_profile.gripper_site
        self._obj_body_name = robot_profile.obj_body
        self.model = mujoco.MjModel.from_xml_path(str(xml_path or robot_profile.xml_path))
        self.model.opt.timestep = SIM_DT
        m = self.model
        self.arm_qposadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in self._arm_joints], dtype=int)
        self.arm_dofadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in self._arm_joints], dtype=int)
        self.drv_qposadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in self._drv_joints], dtype=int)
        self.drv_dofadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in self._drv_joints], dtype=int)
        # Interface aliases compatible with NativePandaPickCube / ShiftedEnv / probes.
        self.robot_arm_qposadr = self.arm_qposadr
        self.robot_qposadr = np.concatenate([self.arm_qposadr, self.drv_qposadr])
        self.floor_sensor_ids = []
        self.ctrl_offset = np.zeros(m.nu, dtype=np.float64)
        self.gripper_site = m.site(self._gripper_site_name).id
        self.obj_body = m.body(self._obj_body_name).id
        self.obj_jnt = m.body(self._obj_body_name).jntadr[0]
        self.obj_qposadr = int(m.jnt_qposadr[self.obj_jnt])
        self.obj_dofadr = int(m.jnt_dofadr[self.obj_jnt])
        self.mocap_target = int(np.asarray(m.body("mocap_target").mocapid).ravel()[0])
        self.ctrl_low = m.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = m.actuator_ctrlrange[:, 1].copy()
        home = m.keyframe("home")
        self.init_qpos = np.array(home.qpos, dtype=np.float64).copy()
        self.init_ctrl = np.array(home.ctrl, dtype=np.float64).copy()
        self.init_obj_pos = self.init_qpos[self.obj_qposadr:self.obj_qposadr + 3].copy()
        self.data: Optional[mujoco.MjData] = None
        self.target_pos: Optional[np.ndarray] = None
        self.target_quat: Optional[np.ndarray] = None
        self.reached_box = 0.0
        self.step_count = 0
        self.ctrl_cmd = self.init_ctrl.copy()

    def reset(self, box_pos=None, target_pos=None, target_quat=None) -> np.ndarray:
        rng = np.random.default_rng()
        bxy = float(self.robot_profile.box_reset_xy)
        txy = float(self.robot_profile.target_reset_xy)
        tz0, tz1 = self.robot_profile.target_reset_z
        if box_pos is None:
            box_pos = self.init_obj_pos + rng.uniform([-bxy, -bxy, 0.0], [bxy, bxy, 0.0])
        if target_pos is None:
            target_pos = self.init_obj_pos + rng.uniform([-txy, -txy, tz0], [txy, txy, tz1])
        if target_quat is None:
            target_quat = np.array([1.0, 0.0, 0.0, 0.0])
        data = mujoco.MjData(self.model)
        qpos = self.init_qpos.copy()
        qpos[self.obj_qposadr:self.obj_qposadr + 3] = box_pos
        data.qpos[:] = qpos
        data.qvel[:] = 0.0
        self.ctrl_cmd = self.init_ctrl.copy()
        data.ctrl[:] = self.ctrl_cmd
        data.mocap_pos[self.mocap_target] = np.asarray(target_pos, dtype=np.float64)
        data.mocap_quat[self.mocap_target] = np.asarray(target_quat, dtype=np.float64)
        mujoco.mj_forward(self.model, data)
        self.data = data
        self.target_pos = np.asarray(target_pos, dtype=np.float64).copy()
        self.target_quat = np.asarray(target_quat, dtype=np.float64).copy()
        self.reached_box = 0.0
        self.step_count = 0
        return self.get_obs()

    def get_obs(self) -> np.ndarray:
        data = self.data
        arm_q = data.qpos[self.arm_qposadr]
        drv_q = data.qpos[self.drv_qposadr]
        box_pos = data.xpos[self.obj_body].copy()
        box_quat = data.xquat[self.obj_body].copy()
        arm_v = data.qvel[self.arm_dofadr]
        drv_v = data.qvel[self.drv_dofadr]
        box_lin = data.qvel[self.obj_dofadr:self.obj_dofadr + 3]
        box_ang = data.qvel[self.obj_dofadr + 3:self.obj_dofadr + 6]
        gripper_pos = data.site_xpos[self.gripper_site].copy()
        gripper_mat = data.site_xmat[self.gripper_site].reshape(-1)
        obj_mat = data.xmat[self.obj_body].reshape(-1)
        target_mat = quat_to_mat(self.target_quat)
        ctrl_minus = np.concatenate([
            data.ctrl[:7] - arm_q,
            np.array([data.ctrl[7] / self.robot_profile.gripper_ctrl_scale - drv_q[0]]),
        ])
        obs = np.concatenate([
            arm_q, drv_q, box_pos, box_quat,
            arm_v, drv_v, box_lin, box_ang,
            gripper_pos, gripper_mat[3:], obj_mat[3:],
            box_pos - gripper_pos,
            self.target_pos - box_pos,
            target_mat.reshape(-1)[:6] - obj_mat[:6],
            ctrl_minus,
        ])
        return obs.astype(np.float32)

    def _reward_terms(self):
        data = self.data
        target_mat = quat_to_mat(self.target_quat)
        box_pos = data.xpos[self.obj_body]
        gripper_pos = data.site_xpos[self.gripper_site]
        pos_err = float(np.linalg.norm(self.target_pos - box_pos))
        rot_err = float(np.linalg.norm(target_mat.reshape(-1)[:6] - data.xmat[self.obj_body].reshape(-1)[:6]))
        box_target = 1.0 - np.tanh(5.0 * (0.9 * pos_err + 0.1 * rot_err))
        gripper_box = 1.0 - np.tanh(5.0 * np.linalg.norm(box_pos - gripper_pos))
        robot_target_qpos = 1.0 - np.tanh(
            np.linalg.norm(data.qpos[self.arm_qposadr] - self.init_qpos[self.arm_qposadr])
        )
        close = float(np.clip((data.qpos[self.drv_qposadr[0]] - 0.05) / 0.45, 0.0, 1.0))
        dist = float(np.linalg.norm(box_pos - gripper_pos))
        near = float(1.0 - np.tanh(50.0 * dist))
        grasp_reward = near * close
        grip_cmd = near * float(np.clip((data.ctrl[7] / 255.0 - 0.30) / 0.70, 0.0, 1.0))
        height = float(box_pos[2] - self.init_obj_pos[2])
        lifted = float(np.clip(height / 0.02, 0.0, 1.0))
        far = float(np.clip((dist - 0.015) / 0.04, 0.0, 1.0))
        closed_far = close * far * (1.0 - lifted)
        lift_reward = close * float(np.clip(height / 0.05, 0.0, 1.0))
        if dist < 0.015 and close > 0.6:
            self.reached_box = 1.0
        return {
            "gripper_box": float(gripper_box),
            "box_target": float(box_target * self.reached_box),
            "grasp": float(grasp_reward),
            "grip_cmd": float(grip_cmd),
            "closed_far": float(closed_far),
            "lift": float(lift_reward),
            "no_floor_collision": 1.0,
            "robot_target_qpos": float(robot_target_qpos),
            "_pos_err": pos_err,
            "_rot_err": rot_err,
            "_raw_box_target": float(box_target),
        }

    def step(self, action: np.ndarray, extra_ctrl: Optional[np.ndarray] = None) -> StepResult:
        assert self.data is not None
        data = self.data
        action = np.asarray(action, dtype=np.float64)
        assert action.shape == (8,), action.shape
        ctrl = self.ctrl_cmd.copy()
        ctrl[:7] = np.clip(ctrl[:7] + action[:7] * ACTION_SCALE, self.ctrl_low[:7], self.ctrl_high[:7])
        gscale = float(self.robot_profile.gripper_action_scale)
        ctrl[7] = np.clip(ctrl[7] + action[7] * gscale, self.ctrl_low[7], self.ctrl_high[7])
        self.ctrl_cmd = ctrl
        data.ctrl[:] = ctrl - self.ctrl_offset
        if extra_ctrl is not None:
            ec = np.asarray(extra_ctrl, dtype=np.float64).reshape(-1)
            data.ctrl[:] += ec[:data.ctrl.shape[0]]
        for _ in range(N_SUBSTEPS):
            mujoco.mj_step(self.model, data)
        self.step_count += 1
        terms = self._reward_terms()
        reward = float(np.clip(sum(terms[k] * REWARD_SCALES[k] for k in REWARD_SCALES), -1e4, 1e4))
        box_pos = data.xpos[self.obj_body]
        out_of_bounds = bool(
            np.any(np.abs(box_pos) > 1.0) or box_pos[2] < 0.0
            or not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel))
        )
        obs = self.get_obs()
        return StepResult(obs=obs, reward=reward, done=out_of_bounds, metrics={
            **{k: v for k, v in terms.items() if not k.startswith("_")},
            "pos_err": terms["_pos_err"],
            "rot_err": terms["_rot_err"],
            "raw_box_target": terms["_raw_box_target"],
        })


def sample_xarm_episodes(env: NativeXArmPickCube, n: int, seed: int):
    rng = np.random.default_rng(seed)
    from robot_envs.profiles import sample_episode_for_profile
    eps = []
    for _ in range(n):
        eps.append(sample_episode_for_profile(rng, env.init_obj_pos, getattr(env, "robot_profile", None)))
    return eps
