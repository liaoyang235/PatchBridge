"""Realistic observation layer: deployable policy input built without privileged
object pose relative to the gripper.

In real deployment the policy cannot read simulator object state. Instead:
  - proprioception: encoder joint angles/velocities, gripper command history;
  - gripper pose: forward kinematics from ENCODER joint angles (affected by joint
    zero offset / calibration error);
  - object pose: camera/VLM perception estimate with an unknown calibration bias
    and noise;
  - target pose: perceived target coordinate (may carry a target observation bias).
All object-relative blocks (obj-gripper, target-obj, object matrix) are computed
from the perceived poses, not from MuJoCo ground truth.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from native_env import (
    EPISODE_LENGTH,
    SUCCESS_THRESHOLD,
    SUCCESS_THRESHOLD_TIGHT,
    quat_to_mat,
)
from perturb import ShiftedEnv

ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"]
FINGER_JOINTS = ["finger_joint1", "finger_joint2"]


class EncoderFK:
    """Gripper site FK from encoder joint values (no simulator state access)."""

    def __init__(self, model: mujoco.MjModel, robot_profile=None):
        if robot_profile is None:
            arm_joints = ARM_JOINTS
            finger_joints = FINGER_JOINTS
            site_name = "gripper"
        else:
            arm_joints = robot_profile.arm_joints
            finger_joints = robot_profile.finger_joints
            site_name = robot_profile.gripper_site
        self.model = model
        self.data = mujoco.MjData(model)
        self.site = model.site(site_name).id
        self.arm_qadr = np.array(
            [model.jnt_qposadr[model.joint(j).id] for j in arm_joints], dtype=int
        )
        self.finger_qadr = np.array(
            [model.jnt_qposadr[model.joint(j).id] for j in finger_joints], dtype=int
        )
        self.home_qpos = np.array(model.keyframe("home").qpos, dtype=np.float64)

    def pose(self, q_arm_enc: np.ndarray, q_fingers_enc: Optional[np.ndarray] = None):
        d = self.data
        d.qpos[:] = self.home_qpos
        d.qpos[self.arm_qadr] = np.asarray(q_arm_enc, dtype=np.float64)
        if q_fingers_enc is not None:
            d.qpos[self.finger_qadr] = np.asarray(q_fingers_enc, dtype=np.float64)
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(self.model, d)
        return (
            d.site_xpos[self.site].copy(),
            d.site_xmat[self.site].reshape(3, 3).copy(),
        )


def quat_wxyz_to_scipy_matrix(quat_wxyz):
    w, x, y, z = [float(v) for v in quat_wxyz]
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def matrix_to_quat_wxyz(mat):
    xyzw = Rotation.from_matrix(np.asarray(mat, dtype=np.float64)).as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)


def _noisy_quat_wxyz(quat_wxyz: np.ndarray, noise_std: float, rng: np.random.Generator) -> np.ndarray:
    if noise_std <= 0:
        return np.asarray(quat_wxyz, dtype=np.float64)
    w, x, y, z = quat_wxyz
    # MuJoCo wxyz -> scipy xyzw
    R = Rotation.from_quat([x, y, z, w])
    dR = Rotation.from_rotvec(rng.normal(0.0, noise_std, 3))
    R2 = dR * R
    xyzw = R2.as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)


def realistic_obs(
    env: ShiftedEnv,
    obs_true: np.ndarray,
    obs_bias: np.ndarray,
    obs_noise_std: float,
    rng: np.random.Generator,
    fk: EncoderFK,
    target_obs_offset: Optional[np.ndarray] = None,
    box_pos_override: Optional[np.ndarray] = None,
    encoder_offset_correction: Optional[np.ndarray] = None,
    base_frame_pose=None,
) -> np.ndarray:
    """Build the 66-d policy observation from deployable sensors only.

    `obs_true` is the ShiftedEnv observation (used only for proprioceptive
    encoder blocks: qpos arm/fingers and ctrl-qpos, which include zero-offset and
    observation noise shifts). Object/target/relative blocks are rebuilt from
    (biased, noisy) perception estimates and encoder FK.
    `encoder_offset_correction` is the calibrated joint zero offset (q_enc - q_true)
    subtracted from encoder readings before building FK and proprioceptive blocks.
    """
    base = env.base
    data = base.data
    model = base.model
    obs_true = np.asarray(obs_true, dtype=np.float64)
    zero_corr = (np.zeros(7) if encoder_offset_correction is None
                 else np.asarray(encoder_offset_correction, dtype=np.float64).reshape(7))

    # proprioception (encoder frame; remove calibrated zero offset if available)
    q_arm_enc = obs_true[0:7] - zero_corr
    q_finger_enc = obs_true[7:9]
    q_arm_vel = obs_true[16:23]
    q_finger_vel = obs_true[23:25]
    box_lin_vel = obs_true[25:28]
    box_ang_vel = obs_true[28:31]

    # gripper FK from encoder joint values (not simulator site_xpos)
    site_pos, site_rot = fk.pose(q_arm_enc, q_finger_enc)

    # camera / VLM object pose perception (true pose only enters the sensor model here)
    box_pos_true = data.xpos[base.obj_body].copy()
    box_quat_true = data.xquat[base.obj_body].copy()
    if box_pos_override is not None:
        box_pos_true = np.asarray(box_pos_override, dtype=np.float64)
    bias = np.asarray(obs_bias, dtype=np.float64).reshape(3)
    meas_pos = box_pos_true + bias + rng.normal(0.0, obs_noise_std, 3)
    meas_quat = _noisy_quat_wxyz(box_quat_true, obs_noise_std * 2.0, rng)
    meas_quat = meas_quat / (np.linalg.norm(meas_quat) + 1e-12)

    # target perceived coordinate (from scene/VLM calibration; may carry bias)
    target_pos = np.asarray(base.target_pos, dtype=np.float64).copy()
    if target_obs_offset is not None:
        target_pos = target_pos + np.asarray(target_obs_offset, dtype=np.float64).reshape(3)
    target_quat = np.asarray(base.target_quat, dtype=np.float64)
    target_mat = quat_to_mat(target_quat)

    if base_frame_pose is not None:
        mount_pos, mount_rot = base_frame_pose
        Rm = np.asarray(mount_rot, dtype=np.float64).reshape(3, 3)
        pm = np.asarray(mount_pos, dtype=np.float64).reshape(3)
        # Express world-frame poses/velocities in the robot base frame so the policy
        # sees the same kinematic frame as during horizontal-mount training.
        site_pos = Rm.T @ (site_pos - pm)
        site_rot = Rm.T @ site_rot
        meas_pos = Rm.T @ (meas_pos - pm)
        meas_quat = matrix_to_quat_wxyz(Rm.T @ quat_to_mat(meas_quat))
        target_pos = Rm.T @ (target_pos - pm)
        target_mat = Rm.T @ target_mat
        box_lin_vel = Rm.T @ box_lin_vel
        box_ang_vel = Rm.T @ box_ang_vel

    obj_mat = quat_to_mat(meas_quat)
    ctrl_minus_qpos = obs_true[58:66].copy()
    ctrl_minus_qpos[:7] = ctrl_minus_qpos[:7] + zero_corr
    obs = np.concatenate([
        np.concatenate([q_arm_enc, q_finger_enc, meas_pos, meas_quat]),  # qpos 16
        np.concatenate([q_arm_vel, q_finger_vel, box_lin_vel, box_ang_vel]),  # qvel 15
        site_pos,  # 3
        site_rot.ravel()[3:],  # 6
        obj_mat.ravel()[3:],  # 6
        meas_pos - site_pos,  # 3
        target_pos - meas_pos,  # 3
        target_mat.ravel()[:6] - obj_mat.ravel()[:6],  # 6
        ctrl_minus_qpos,  # ctrl - qpos_encoder (8)
    ])
    return obs.astype(np.float32)


def evaluate_scenario_realistic(
    policy,
    episodes,
    space,
    group,
    obs_bias=(0.0, 0.0, 0.0),
    obs_noise_std: float = 0.0,
    seed: int = 0,
    max_steps: int = EPISODE_LENGTH,
    encoder_offset_correction=None,
    object_spec=None,
    robot_mount=None,
    base_frame_normalization: Optional[bool] = None,
    mount_adaptation=None,
    robot_profile=None,
):
    """Evaluate a policy using the realistic observation layer (no privileged obs)."""
    import torch

    env = ShiftedEnv(space=space, group=group, object_spec=object_spec,
                     robot_mount=robot_mount, mount_adaptation=mount_adaptation,
                     robot_profile=robot_profile)
    if base_frame_normalization is None:
        base_frame_normalization = bool((mount_adaptation or {}).get("base_frame_obs", False))
    fk = EncoderFK(env.base.model, env.robot_profile)
    bias = np.asarray(obs_bias, dtype=np.float64).reshape(3)
    target_bias = getattr(space, "target_obs_offset", None)
    base_frame_pose = None
    if base_frame_normalization:
        from perturb import RobotMountSpec  # local import to avoid overhead in default path
        mount = robot_mount if robot_mount is not None else env.robot_mount
        base_frame_pose = (np.asarray(mount.pos, dtype=np.float64),
                           quat_to_mat(np.asarray(mount.quat_wxyz, dtype=np.float64)))
    res_list = []
    for ep_i, (box_pos, target_pos) in enumerate(episodes):
        rng = np.random.default_rng(seed * 100000 + ep_i + 12345)
        obs_true = env.reset(box_pos=box_pos, target_pos=target_pos)
        obs = realistic_obs(env, obs_true, bias, obs_noise_std, rng, fk, target_obs_offset=target_bias,
                            encoder_offset_correction=encoder_offset_correction,
                            base_frame_pose=base_frame_pose)
        total_reward = 0.0
        best_pos_err = float("inf")
        ever_05 = False
        ever_025 = False
        final = {}
        steps = 0
        done = False
        for t in range(max_steps):
            with torch.no_grad():
                action = policy(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
            step_res = env.step(action)
            total_reward += step_res.reward
            pos_err = step_res.metrics["pos_err"]
            best_pos_err = min(best_pos_err, pos_err)
            ever_05 |= pos_err < SUCCESS_THRESHOLD
            ever_025 |= pos_err < SUCCESS_THRESHOLD_TIGHT
            final = step_res.metrics
            done = step_res.done
            steps = t + 1
            if done:
                break
            obs = realistic_obs(env, step_res.obs, bias, obs_noise_std, rng, fk, target_obs_offset=target_bias,
                                encoder_offset_correction=encoder_offset_correction)
        final_pos_err = float(final["pos_err"])
        res_list.append({
            "steps": steps,
            "done": done,
            "reward": total_reward,
            "final_pos_err": final_pos_err,
            "best_pos_err": float(best_pos_err),
            "final_rot_err": float(final["rot_err"]),
            "success_final_0.05": bool(final_pos_err < SUCCESS_THRESHOLD),
            "success_final_0.025": bool(final_pos_err < SUCCESS_THRESHOLD_TIGHT),
            "success_any_0.05": bool(ever_05),
            "success_any_0.025": bool(ever_025),
        })
    summary = {
        "success_final_0.05": float(np.mean([r["success_final_0.05"] for r in res_list])),
        "success_final_0.025": float(np.mean([r["success_final_0.025"] for r in res_list])),
        "success_any_0.05": float(np.mean([r["success_any_0.05"] for r in res_list])),
        "mean_reward": float(np.mean([r["reward"] for r in res_list])),
        "mean_final_pos_err": float(np.mean([r["final_pos_err"] for r in res_list])),
        "mean_best_pos_err": float(np.mean([r["best_pos_err"] for r in res_list])),
        "mean_final_rot_err": float(np.mean([r["final_rot_err"] for r in res_list])),
    }
    return summary, res_list
