"""Generic multi-robot 7-DOF PickCube MJX task (profile selected by ROBOT_PROFILE).

The task XML supplies 7 arm joints and the shared xArm-style parallel-jaw hand
(2 driver joints, gripper ctrl 0..255).  Observation is the same 66-d layout as
PandaPickCube; action is 8-d: 7 arm joint deltas (0.04 rad) + gripper noise
target delta (40 ctrl units).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco import mjx
from mujoco.mjx._src import math
import mujoco
import numpy as np

from mujoco_playground._src import mjx_env
from mujoco_playground._src.mjx_env import State

from robot_envs.profiles import get_profile

ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"]
DRIVER_JOINTS = ["left_driver_joint", "right_driver_joint"]
GRIPPER_SITE = "gripper"
OBJ_BODY = "box"
GRIPPER_CTRL_SCALE = 300.0  # ctrl 0..255 -> 0..0.85 in ctrl-qpos obs


def default_config() -> config_dict.ConfigDict:
  return config_dict.create(
      ctrl_dt=0.02,
      sim_dt=0.005,
      episode_length=150,
      action_repeat=1,
      action_scale=0.04,
      gripper_action_scale=40.0,
      reward_config=config_dict.create(
          scales=config_dict.create(
              gripper_box=1.0,
              box_target=10.0,
              grasp=3.0,
              grip_cmd=1.0,
              closed_far=-0.5,
              lift=5.0,
              no_floor_collision=0.0,
              robot_target_qpos=0.3,
          )
      ),
      impl="warp",
      naconmax=24 * 2048,
      naccdmax=24 * 2048,
      njmax=2048,
  )


class RobotPickCube(mjx_env.MjxEnv):
  def __init__(
      self,
      config: config_dict.ConfigDict = default_config(),
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
  ):
    super().__init__(config, config_overrides)
    self._profile = get_profile(os.environ.get("ROBOT_PROFILE", "xarm7"))
    self._xml_path = str(self._profile.xml_path)
    self._arm_joints = list(self._profile.arm_joints)
    self._driver_joints = list(self._profile.finger_joints)
    self._gripper_site_name = self._profile.gripper_site
    self._obj_body_name = self._profile.obj_body
    mj_model = mujoco.MjModel.from_xml_path(self._xml_path)
    mj_model.opt.timestep = self.sim_dt
    self._mj_model = mj_model
    self._mjx_model = mjx_env.put_model(mj_model, impl=self._config.impl)
    self._action_scale = float(config.action_scale)
    self._gripper_action_scale = float(config.get("gripper_action_scale", 40.0))

    m = self._mj_model
    self._arm_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in self._arm_joints], dtype=int)
    self._drv_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in self._driver_joints], dtype=int)
    self._arm_dof = np.array([m.jnt_dofadr[m.joint(j).id] for j in self._arm_joints], dtype=int)
    self._drv_dof = np.array([m.jnt_dofadr[m.joint(j).id] for j in self._driver_joints], dtype=int)
    self._gripper_site = m.site(self._gripper_site_name).id
    self._obj_body = m.body(self._obj_body_name).id
    self._obj_jnt = m.body(OBJ_BODY).jntadr[0]
    self._obj_qposadr = int(m.jnt_qposadr[self._obj_jnt])
    self._obj_dofadr = int(m.jnt_dofadr[self._obj_jnt])
    self._mocap_target = int(np.asarray(m.body("mocap_target").mocapid).ravel()[0])
    self._lowers = m.actuator_ctrlrange[:, 0].copy()
    self._uppers = m.actuator_ctrlrange[:, 1].copy()
    self._init_q = np.array(m.keyframe("home").qpos, dtype=np.float64)
    self._init_ctrl = np.array(m.keyframe("home").ctrl, dtype=np.float64)
    self._init_obj_pos = self._init_q[self._obj_qposadr:self._obj_qposadr + 3].copy()

  @property
  def xml_path(self) -> str:
    return self._xml_path

  @property
  def action_size(self) -> int:
    return int(self.mjx_model.nu)

  @property
  def mj_model(self) -> mujoco.MjModel:
    return self._mj_model

  @property
  def mjx_model(self) -> mjx.Model:
    return self._mjx_model

  def reset(self, rng: jax.Array) -> State:
    rng, rng_box, rng_target = jax.random.split(rng, 3)
    init_obj = jp.asarray(self._init_obj_pos, dtype=jp.float32)
    bxy = float(self._profile.box_reset_xy)
    txy = float(self._profile.target_reset_xy)
    tz0, tz1 = self._profile.target_reset_z
    box_pos = jax.random.uniform(
        rng_box, (3,),
        minval=jp.array([-bxy, -bxy, 0.0]),
        maxval=jp.array([bxy, bxy, 0.0]),
    ) + init_obj
    target_pos = jax.random.uniform(
        rng_target, (3,),
        minval=jp.array([-txy, -txy, tz0]),
        maxval=jp.array([txy, txy, tz1]),
    ) + init_obj
    target_quat = jp.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    init_q = jp.asarray(self._init_q, dtype=jp.float32).at[
        self._obj_qposadr:self._obj_qposadr + 3
    ].set(box_pos)
    data = mjx_env.make_data(
        self._mj_model,
        qpos=init_q,
        qvel=jp.zeros(self._mjx_model.nv, dtype=float),
        ctrl=jp.asarray(self._init_ctrl, dtype=jp.float32),
        impl=self._mjx_model.impl.value,
        naconmax=self._config.naconmax,
        naccdmax=self._config.naccdmax,
        njmax=self._config.njmax,
    )
    data = data.replace(
        mocap_pos=data.mocap_pos.at[self._mocap_target, :].set(target_pos),
        mocap_quat=data.mocap_quat.at[self._mocap_target, :].set(target_quat),
    )
    metrics = {
        "out_of_bounds": jp.array(0.0, dtype=float),
        **{k: 0.0 for k in self._config.reward_config.scales.keys()},
    }
    info = {"rng": rng, "target_pos": target_pos, "reached_box": 0.0}
    obs = self._get_obs(data, info)
    state = State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)
    return state

  def _get_obs(self, data: mjx.Data, info: dict[str, Any]) -> jax.Array:
    arm_q = data.qpos[self._arm_qadr]
    drv_q = data.qpos[self._drv_qadr]
    box_pos = data.xpos[self._obj_body]
    box_quat = data.xquat[self._obj_body]
    qpos_vec = jp.concatenate([arm_q, drv_q, box_pos, box_quat])

    arm_v = data.qvel[self._arm_dof]
    drv_v = data.qvel[self._drv_dof]
    obj_lin = data.qvel[self._obj_dofadr:self._obj_dofadr + 3]
    obj_ang = data.qvel[self._obj_dofadr + 3:self._obj_dofadr + 6]
    qvel_vec = jp.concatenate([arm_v, drv_v, obj_lin, obj_ang])

    gripper_pos = data.site_xpos[self._gripper_site]
    gripper_mat = data.site_xmat[self._gripper_site].ravel()
    target_mat = math.quat_to_mat(data.mocap_quat[self._mocap_target])
    obj_mat = data.xmat[self._obj_body].ravel()
    ctrl_vec = jp.concatenate([
        data.ctrl[:7] - arm_q,
        jp.array([data.ctrl[7] / GRIPPER_CTRL_SCALE - drv_q[0]]),
    ])
    return jp.concatenate([
        qpos_vec,
        qvel_vec,
        gripper_pos,
        gripper_mat[3:],
        obj_mat[3:],
        box_pos - gripper_pos,
        info["target_pos"] - box_pos,
        target_mat.ravel()[:6] - obj_mat[:6],
        ctrl_vec,
    ])

  def _get_reward(self, data: mjx.Data, info: Dict[str, Any]) -> Dict[str, Any]:
    target_pos = info["target_pos"]
    box_pos = data.xpos[self._obj_body]
    gripper_pos = data.site_xpos[self._gripper_site]
    pos_err = jp.linalg.norm(target_pos - box_pos)
    box_mat = data.xmat[self._obj_body]
    target_mat = math.quat_to_mat(data.mocap_quat[self._mocap_target])
    rot_err = jp.linalg.norm(target_mat.ravel()[:6] - box_mat.ravel()[:6])
    box_target = 1.0 - jp.tanh(5.0 * (0.9 * pos_err + 0.1 * rot_err))
    gripper_box = 1.0 - jp.tanh(5.0 * jp.linalg.norm(box_pos - gripper_pos))
    robot_target_qpos = 1.0 - jp.tanh(
        jp.linalg.norm(data.qpos[self._arm_qadr] - jp.asarray(self._init_q[self._arm_qadr]))
    )
    close = jp.clip((data.qpos[self._drv_qadr[0]] - 0.05) / 0.45, 0.0, 1.0)
    dist = jp.linalg.norm(box_pos - gripper_pos)
    near = 1.0 - jp.tanh(50.0 * dist)
    grasp_reward = near * close
    grip_cmd = near * jp.clip((data.ctrl[7] / 255.0 - 0.30) / 0.70, 0.0, 1.0)
    height = box_pos[2] - jp.asarray(self._init_obj_pos[2], dtype=float)
    lifted = jp.clip(height / 0.02, 0.0, 1.0)
    far = jp.clip((dist - 0.015) / 0.04, 0.0, 1.0)
    closed_far = close * far * (1.0 - lifted)
    lift_reward = close * jp.clip(height / 0.05, 0.0, 1.0)
    info["reached_box"] = 1.0 * jp.maximum(
        info["reached_box"],
        (dist < 0.015) * (close > 0.6),
    )
    return {
        "gripper_box": gripper_box,
        "box_target": box_target * info["reached_box"],
        "grasp": grasp_reward,
        "grip_cmd": grip_cmd,
        "closed_far": closed_far,
        "lift": lift_reward,
        "no_floor_collision": jp.array(1.0),
        "robot_target_qpos": robot_target_qpos,
    }

  def step(self, state: State, action: jax.Array) -> State:
    ctrl_arm = jp.clip(
        state.data.ctrl[:7] + action[:7] * self._action_scale,
        jp.asarray(self._lowers[:7]), jp.asarray(self._uppers[:7]),
    )
    ctrl_g = jp.clip(
        state.data.ctrl[7] + action[7] * self._gripper_action_scale,
        self._lowers[7], self._uppers[7],
    )
    ctrl = jp.concatenate([ctrl_arm, jp.array([ctrl_g])])
    data = mjx_env.step(self._mjx_model, state.data, ctrl, self.n_substeps)
    raw_rewards = self._get_reward(data, state.info)
    rewards = {k: v * self._config.reward_config.scales[k] for k, v in raw_rewards.items()}
    reward = jp.clip(sum(rewards.values()), -1e4, 1e4)
    box_pos = data.xpos[self._obj_body]
    out_of_bounds = jp.any(jp.abs(box_pos) > 1.0) | (box_pos[2] < 0.0)
    done = (out_of_bounds | jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()).astype(float)
    state.metrics.update(**raw_rewards, out_of_bounds=out_of_bounds.astype(float))
    obs = self._get_obs(data, state.info)
    return State(data, obs, reward, done, state.metrics, state.info)
