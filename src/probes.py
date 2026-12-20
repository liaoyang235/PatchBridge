"""Probe primitives for active calibration in the native MuJoCo PandaPickCube.

Stage 0 (space calibration):
  `probe_space` — low-amplitude joint steps, multi-joint chirp sweep, and a
  gripper open/close cycle. Records commanded ctrl, encoder joint positions,
  joint velocities, actuator torque estimates (`tau_est`), gripper contact
  forces. Used to estimate zero offset, kp/kv, and action delay.

Stage 1 (object-group calibration):
  `probe_group_grasp_lift` — closed-loop IK grasp of the box, gripper close,
  and a light 2 cm lift. Records the same sensor fields + visual box position.
  Used to estimate mass, COM (via joint torque vs Jacobian), grip force margin
  / slip (contact normal force + relative box motion), and contact compliance.

Traces are stored as plain numpy dicts (`save_probe_trace` -> .npz with JSON
meta) so downstream estimators can consume them without simulator internals.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from native_env import ACTION_SCALE, NativePandaPickCube, StepResult
from perturb import ShiftedEnv
from robot_envs.profiles import get_profile

CTRL_DT = 0.02
# Nominal sensor noise std (multiplied by `sensor_noise_scale`).
BASE_SENSOR_NOISE = {
    "q": 2e-4,  # rad
    "dq": 2e-3,  # rad/s
    "tau": 0.05,  # Nm
    "force": 0.05,  # N
    "visual_pos": 2e-3,  # m
}


# ---------------------------------------------------------------------------
# Kinematics / IK helpers (native MuJoCo, no JAX needed)
# ---------------------------------------------------------------------------
class PandaIK:
    """Damped least-squares IK for the gripper site with fixed orientation.

    Robot-agnostic: joint names/site/keyframe come from the active RobotProfile
    (defaults to Panda for backwards compatibility).
    """

    def __init__(self, model: mujoco.MjModel, robot_profile=None, n_arm: int = 7):
        self.model = model
        self.profile = robot_profile
        if self.profile is None:
            try:
                self.profile = get_profile("panda")
            except Exception:
                self.profile = None
        arm_joints = (self.profile.arm_joints if self.profile is not None
                      else ["joint1", "joint2", "joint3", "joint4",
                            "joint5", "joint6", "joint7"])
        site_name = self.profile.gripper_site if self.profile is not None else "gripper"
        self.data = mujoco.MjData(model)
        self.site = model.site(site_name).id
        self.n_arm = n_arm
        self.arm_qadr = np.array(
            [model.jnt_qposadr[model.joint(j).id] for j in arm_joints[:n_arm]], dtype=int
        )
        lo = np.array([model.actuator_ctrlrange[i, 0] for i in range(n_arm)], dtype=np.float64)
        hi = np.array([model.actuator_ctrlrange[i, 1] for i in range(n_arm)], dtype=np.float64)
        for k, jn in enumerate(arm_joints[:n_arm]):
            jid = model.joint(jn).id
            jlo, jhi = model.jnt_range[jid]
            if jhi > jlo:
                lo[k] = max(lo[k], jlo)
                hi[k] = min(hi[k], jhi)
        self.low = lo
        self.high = hi
        self.down_rot = self._reference_down_rotation()

    def _reference_down_rotation(self) -> np.ndarray:
        """Gripper orientation from the profile IK keyframe (top-down grasp)."""
        key_name = (self.profile.ik_keyframe if self.profile is not None else "pickup")
        key = self.model.keyframe(key_name)
        self.data.qpos[:] = np.asarray(key.qpos, dtype=np.float64)
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xmat[self.site].reshape(3, 3).copy()

    def fk(self, q_arm: np.ndarray):
        self.data.qpos[:] = 0.0
        self.data.qpos[self.arm_qadr] = np.asarray(q_arm, dtype=np.float64)
        mujoco.mj_kinematics(self.model, self.data)
        return (
            self.data.site_xpos[self.site].copy(),
            self.data.site_xmat[self.site].reshape(3, 3).copy(),
        )

    def solve(
        self,
        target_pos: np.ndarray,
        target_rot: Optional[np.ndarray] = None,
        q_init: Optional[np.ndarray] = None,
        max_iter: int = 80,
        lam: float = 1e-2,
        rot_weight: float = 0.4,
    ):
        if target_rot is None:
            target_rot = self.down_rot
        if q_init is None:
            key_name = (self.profile.ik_keyframe if self.profile is not None else "home")
            q_init = self.model.keyframe(key_name).ctrl[: self.n_arm]
        q = np.asarray(q_init, dtype=np.float64).copy()
        eps = 1e-5
        ep = er = np.zeros(3)
        for _ in range(max_iter):
            pos, rot = self.fk(q)
            ep = np.asarray(target_pos, dtype=np.float64) - pos
            er = Rotation.from_matrix(target_rot @ rot.T).as_rotvec()
            if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(er) < 1e-3:
                break
            err = np.concatenate([ep, rot_weight * er])
            J = np.zeros((6, self.n_arm))
            for j in range(self.n_arm):
                q2 = q.copy()
                q2[j] += eps
                p2, r2 = self.fk(q2)
                J[:3, j] = (p2 - pos) / eps
                J[3:, j] = Rotation.from_matrix(r2 @ rot.T).as_rotvec() / eps
            dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), err)
            n = np.linalg.norm(dq)
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, self.low, self.high)
        return q


# ---------------------------------------------------------------------------
# Sensor readout / trace recording
# ---------------------------------------------------------------------------
def read_sensors(
    env: ShiftedEnv,
    noise_rng: Optional[np.random.Generator] = None,
    noise_scale: float = 0.0,
) -> Dict[str, Any]:
    base = env.base
    model = base.model
    data = base.data

    q_arm = data.qpos[base.robot_qposadr[:7]].copy()
    q_arm_enc = q_arm + env._zero_offset_obs  # encoder calibration error
    profile = getattr(base, "robot_profile", None)
    arm_joints = (profile.arm_joints if profile is not None else
                  ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"])
    finger_joints = (profile.finger_joints if profile is not None else
                     ["finger_joint1", "finger_joint2"])
    q_fingers = data.qpos[base.robot_qposadr[7:9]].copy()
    q = np.concatenate([q_arm_enc, q_fingers])
    dof_ids = np.array(
        [model.jnt_dofadr[model.joint(j).id] for j in
         list(arm_joints[:7]) + list(finger_joints[:2])],
        dtype=int,
    )
    dq = data.qvel[dof_ids].copy()
    tau = data.actuator_force[:8].copy()

    contact_hook = getattr(env, "contact_summary", None)
    if callable(contact_hook):
        n_box, normal_total, normal_fingers, normal_nonfloor = contact_hook()
    else:
        box_geom = int(model.geom("box").id)
        floor_geom = int(model.geom("floor").id)
        pad_names = (profile.finger_pad_geoms if profile is not None else
                     ("left_finger_pad", "right_finger_pad"))
        finger_geoms = {
            int(model.geom(g).id) for g in pad_names
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g) >= 0
        }
        n_box = 0
        normal_total = 0.0
        normal_fingers = 0.0
        normal_nonfloor = 0.0
        for i in range(data.ncon):
            c = data.contact[i]
            if c.geom1 == box_geom or c.geom2 == box_geom:
                other = c.geom2 if c.geom1 == box_geom else c.geom1
                f = np.zeros(6)
                mujoco.mj_contactForce(model, data, i, f)
                n_box += 1
                normal_total += abs(float(f[0]))
                if other != floor_geom:
                    normal_nonfloor += abs(float(f[0]))
                if other in finger_geoms:
                    normal_fingers += abs(float(f[0]))

    site_pos = data.site_xpos[base.gripper_site].copy()
    box_pos_visual = data.xpos[base.obj_body].copy()
    box_quat_visual = data.xquat[base.obj_body].copy()

    out: Dict[str, Any] = {
        "q": q,
        "dq": dq,
        "tau": tau,
        "ctrl_cmd": base.ctrl_cmd.copy(),
        "site_pos": site_pos,
        "box_visual_pos": box_pos_visual,
        "box_visual_quat": box_quat_visual,
        "box_contact_count": float(n_box),
        "box_contact_normal_sum": float(normal_total),
        "box_finger_normal_sum": float(normal_fingers),
        "box_nonfloor_normal_sum": float(normal_nonfloor),
    }
    if noise_rng is not None and noise_scale > 0.0:
        out["q"] = out["q"] + noise_rng.normal(0.0, noise_scale * BASE_SENSOR_NOISE["q"], 9)
        out["dq"] = out["dq"] + noise_rng.normal(0.0, noise_scale * BASE_SENSOR_NOISE["dq"], 9)
        out["tau"] = out["tau"] + noise_rng.normal(0.0, noise_scale * BASE_SENSOR_NOISE["tau"], 8)
        for k in ("box_contact_normal_sum", "box_finger_normal_sum"):
            out[k] = float(out[k] + noise_rng.normal(0.0, noise_scale * BASE_SENSOR_NOISE["force"]))
        out["box_visual_pos"] = out["box_visual_pos"] + noise_rng.normal(
            0.0, noise_scale * BASE_SENSOR_NOISE["visual_pos"], 3
        )
    return out


@dataclass
class ProbeRecorder:
    phases: List[str] = field(default_factory=list)
    frames: List[Dict[str, Any]] = field(default_factory=list)

    def add(self, phase: str, sensors: Dict[str, Any]) -> None:
        self.phases.append(phase)
        self.frames.append(sensors)

    def finalize(self, meta: Dict[str, Any]) -> Dict[str, Any]:
        scalar_keys = ["q", "dq", "tau", "ctrl_cmd", "action_sent", "site_pos",
                       "box_visual_pos", "box_visual_quat", "box_contact_count",
                       "box_contact_normal_sum", "box_finger_normal_sum",
                       "box_nonfloor_normal_sum"]
        arrays = {k: np.asarray([f[k] for f in self.frames], dtype=np.float64) for k in scalar_keys}
        arrays["phase"] = np.asarray(self.phases)
        arrays["t"] = np.arange(len(self.frames), dtype=np.float64) * CTRL_DT
        arrays["meta_json"] = np.asarray(json.dumps(meta))
        return arrays


def save_probe_trace(trace: Dict[str, Any], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **trace)


def load_probe_trace(path: str | Path) -> Dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    out["meta"] = json.loads(str(out.pop("meta_json")))
    return out


class _ProbeController:
    """Shared scripted low-level controller for probes."""

    def __init__(
        self,
        env: ShiftedEnv,
        sensor_noise_scale: float = 0.0,
        seed: int = 0,
    ):
        self.env = env
        self.base = env.base
        self.rec = ProbeRecorder()
        self.noise_rng = np.random.default_rng(seed + 991)
        self.noise_scale = sensor_noise_scale
        self.ik = None
        self.profile = getattr(env, "robot_profile", None) or getattr(base, "robot_profile", None) or get_profile("panda")
        self.action_scale = float(getattr(self.profile, "action_scale", ACTION_SCALE))
        self.grip_scale = float(getattr(self.profile, "gripper_action_scale", ACTION_SCALE))
        self.grip_tol = max(5e-4, 0.002 * float(getattr(self.profile, "gripper_ctrl_max", 0.04)))

    def ensure_ik(self) -> PandaIK:
        if self.ik is None:
            self.ik = PandaIK(self.env.model, self.profile)
        return self.ik

    def record(self, phase: str) -> None:
        self.rec.add(
            phase,
            read_sensors(self.env, self.noise_rng, self.noise_scale),
        )

    def step_action(self, action: np.ndarray, phase: str) -> StepResult:
        action = np.asarray(action, dtype=np.float64)
        res = self.env.step(action)
        self.record(phase)
        self.rec.frames[-1]["action_sent"] = action.copy()
        return res

    def goto_joints(
        self,
        q_arm_target: np.ndarray,
        g_target: Optional[float] = None,
        max_steps: int = 80,
        tol: float = 0.004,
        vel_tol: float = 0.05,
        gain: float = 0.4,
        phase: str = "move",
    ):
        """Drive ctrl_cmd toward joint targets via damped delta actions."""
        q_arm_target = np.asarray(q_arm_target, dtype=np.float64)
        last_res = None
        for _ in range(max_steps):
            cur = self.base.ctrl_cmd
            dq = np.clip((q_arm_target - cur[:7]) / self.action_scale, -1.0, 1.0) * gain
            if g_target is None:
                dg = 0.0
            else:
                dg = (
                    float(np.clip((g_target - cur[7]) / self.grip_scale, -1.0, 1.0))
                    * gain
                )
            last_res = self.step_action(np.r_[dq, dg], phase)
            arm_err = np.max(np.abs(self.base.ctrl_cmd[:7] - q_arm_target))
            grip_ok = g_target is None or abs(self.base.ctrl_cmd[7] - g_target) < self.grip_tol
            vel_ok = np.max(np.abs(self.base.data.qvel[:7])) < vel_tol
            if arm_err < tol and grip_ok and vel_ok:
                break
        return last_res

    def _goto_cart_point(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        g_target: Optional[float],
        phase: str,
        max_outer: int = 8,
        pos_tol: float = 0.002,
    ):
        """Closed-loop Cartesian point move with integral droop correction."""
        ik = self.ensure_ik()
        cmd_site = np.asarray(target_pos, dtype=np.float64).copy()
        q = self.base.ctrl_cmd[:7].copy()
        last_res = None
        for _ in range(max_outer):
            cur_site = self.base.data.site_xpos[self.base.gripper_site].copy()
            err = target_pos - cur_site
            if np.linalg.norm(err) < pos_tol:
                break
            # Correct the commanded Cartesian pose by the measured residual
            # (absorbs PD steady-state droop / model error).
            if np.linalg.norm(err) > 0.05:
                err = err * (0.05 / np.linalg.norm(err))
            cmd_site = cmd_site + err
            # Keep the command inside the reachable workspace box.
            wx = getattr(self.profile, "probe_workspace_x", (0.25, 0.77))
            wy = getattr(self.profile, "probe_workspace_y", (-0.32, 0.32))
            cmd_site[0] = np.clip(cmd_site[0], wx[0], wx[1])
            cmd_site[1] = np.clip(cmd_site[1], wy[0], wy[1])
            cmd_site[2] = np.clip(cmd_site[2], 0.01, 0.5)
            q = ik.solve(cmd_site, target_rot, q)
            last_res = self.goto_joints(
                q, g_target=g_target, max_steps=50, phase=phase
            )
        return last_res

    def servo_cart(
        self,
        target_pos: np.ndarray,
        target_rot: Optional[np.ndarray] = None,
        g_target: Optional[float] = None,
        phase: str = "move",
        max_steps: int = 200,
        pos_tol: float = 0.002,
        rot_tol: float = 0.03,
        vel_tol: float = 0.05,
        max_joint_step: float = 0.008,
        lam: float = 0.05,
        rot_weight: float = 0.4,
        kp_pos: float = 1.0,
        kp_rot: float = 1.0,
        kd_pos: float = 0.08,
        kd_rot: float = 0.08,
    ):
        """Resolved-rate Cartesian servo with end-effector velocity damping."""
        ik = self.ensure_ik()
        if target_rot is None:
            target_rot = ik.down_rot
        target_pos = np.asarray(target_pos, dtype=np.float64)
        model = self.base.model
        site = self.base.gripper_site
        last_res = None
        settled = 0
        for _ in range(max_steps):
            data = self.base.data
            site_pos = data.site_xpos[site].copy()
            site_rot = data.site_xmat[site].reshape(3, 3).copy()
            e_pos = target_pos - site_pos
            e_rot = Rotation.from_matrix(target_rot @ site_rot.T).as_rotvec()
            jacp = np.zeros((3, model.nv))
            jacr = np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, data, jacp, jacr, site)
            Jp = jacp[:, :7]
            Jr = jacr[:, :7]
            qvel = data.qvel[:7]
            v_site = Jp @ qvel
            w_site = Jr @ qvel
            v_des = kp_pos * e_pos - kd_pos * v_site
            w_des = kp_rot * e_rot - kd_rot * w_site
            J = np.vstack([Jp, rot_weight * Jr])
            twist = np.concatenate([v_des, rot_weight * w_des])
            dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), twist)
            n = np.max(np.abs(dq))
            if n > max_joint_step:
                dq *= max_joint_step / n
            a_arm = np.clip(dq / self.action_scale, -1.0, 1.0)
            if g_target is None:
                a_g = 0.0
            else:
                a_g = float(
                    np.clip((g_target - self.base.ctrl_cmd[7]) / self.grip_scale, -1.0, 1.0)
                ) * 0.4
            last_res = self.step_action(np.r_[a_arm, a_g], phase)
            pose_ok = np.linalg.norm(e_pos) < pos_tol and np.linalg.norm(e_rot) < rot_tol
            vel_ok = (
                np.linalg.norm(v_site) < vel_tol and np.linalg.norm(w_site) < 0.2
            )
            grip_ok = g_target is None or abs(self.base.ctrl_cmd[7] - g_target) < self.grip_tol
            if pose_ok and vel_ok and grip_ok:
                settled += 1
                if settled >= 3:
                    break
            else:
                settled = 0
        return last_res

    def goto_cart(
        self,
        target_pos: np.ndarray,
        target_rot: Optional[np.ndarray] = None,
        g_target: Optional[float] = None,
        phase: str = "move",
        n_waypoints: int = 1,
        max_outer: int = 8,
        pos_tol: float = 0.002,
    ):
        """Move to a Cartesian target, optionally via linear waypoints."""
        ik = self.ensure_ik()
        if target_rot is None:
            target_rot = ik.down_rot
        target_pos = np.asarray(target_pos, dtype=np.float64)
        start = self.base.data.site_xpos[self.base.gripper_site].copy()
        last_res = None
        for k in range(1, n_waypoints + 1):
            wp = start + (target_pos - start) * (k / n_waypoints)
            last_res = self._goto_cart_point(
                wp, target_rot, g_target, phase, max_outer=max_outer, pos_tol=pos_tol
            )
        return last_res


# ---------------------------------------------------------------------------
# Stage 0: space probe
# ---------------------------------------------------------------------------
def probe_space(
    env: ShiftedEnv,
    sensor_noise_scale: float = 0.0,
    seed: int = 0,
    hold_steps: int = 12,
    step_amp: float = 0.06,
    step_hold: int = 10,
    chirp_steps: int = 80,
    chirp_amp: float = 0.03,
    chirp_f0: float = 0.5,
    chirp_f1: float = 2.5,
    gripper_hold_steps: int = 15,
) -> Dict[str, Any]:
    """Low-amplitude system-identification probe for theta_space."""
    def _vec7(v):
        a = np.asarray(v, dtype=np.float64)
        if a.ndim == 0:
            return np.full(7, float(a))
        return a.reshape(7)
    step_amps = _vec7(step_amp)
    chirp_amps = _vec7(chirp_amp)
    ctrl = _ProbeController(env, sensor_noise_scale, seed)
    # Keep object at rest away from the arm; arm starts at home keyframe.
    pbx = float(getattr(ctrl.profile, "probe_box_x", 0.70))
    env.reset(box_pos=np.array([pbx, 0.0, 0.03]), target_pos=np.array([pbx, 0.0, 0.25]))
    home = env.base.ctrl_cmd[:7].copy()

    # 1) static hold at home
    for _ in range(hold_steps):
        ctrl.step_action(np.zeros(8), "hold_home")

    # 2) per-joint small step and return
    for j in range(7):
        q_target = home.copy()
        q_target[j] += step_amps[j]
        ctrl.goto_joints(q_target, phase=f"step_j{j + 1}", max_steps=25)
        for _ in range(step_hold):
            ctrl.step_action(np.zeros(8), f"hold_step_j{j + 1}")
        ctrl.goto_joints(home, phase=f"return_j{j + 1}", max_steps=25)
        for _ in range(4):
            ctrl.step_action(np.zeros(8), "hold_return")

    # 3) multi-joint chirp sweep (0.5 -> 2.5 Hz)
    for t in range(chirp_steps):
        tsec = t * CTRL_DT
        freq = chirp_f0 + (chirp_f1 - chirp_f0) * t / max(1, chirp_steps - 1)
        phases = np.arange(7) * 0.4
        target = home + chirp_amps * np.sin(2.0 * np.pi * freq * tsec + phases)
        cur = env.base.ctrl_cmd
        d_arm = np.clip((target - cur[:7]) / ctrl.action_scale, -1.0, 1.0)
        ctrl.step_action(np.r_[d_arm, 0.0], "chirp")
    ctrl.goto_joints(home, phase="return_home", max_steps=30)

    # 4) gripper open/close cycle
    g_closed = float(getattr(ctrl.profile, "gripper_closed_ctrl", 0.0))
    g_open = float(getattr(ctrl.profile, "gripper_open_ctrl", 0.04))
    for g_target, phase in [(g_closed, "gripper_close"), (g_open, "gripper_open")]:
        for _ in range(gripper_hold_steps):
            cur = env.base.ctrl_cmd
            d_arm = np.clip((home - cur[:7]) / ctrl.action_scale, -1.0, 1.0)
            dg = float(np.clip((g_target - cur[7]) / ctrl.grip_scale, -1.0, 1.0))
            ctrl.step_action(np.r_[d_arm, dg], phase)
            if abs(cur[7] - g_target) < ctrl.grip_tol:
                # still hold to let fingers settle
                for _ in range(5):
                    ctrl.step_action(np.r_[np.zeros(7), dg], phase)

    meta = {
        "probe_type": "space",
        "dt": CTRL_DT,
        "hold_steps": hold_steps,
        "step_amp": step_amps.tolist(),
        "step_hold": step_hold,
        "chirp_steps": chirp_steps,
        "chirp_amp": chirp_amps.tolist(),
        "chirp_f0": chirp_f0,
        "chirp_f1": chirp_f1,
        "sensor_noise_scale": sensor_noise_scale,
    }
    return ctrl.rec.finalize(meta)


# ---------------------------------------------------------------------------
# Stage 1: object group probe (grasp + light lift)
# ---------------------------------------------------------------------------
def probe_group_grasp_lift(
    env: ShiftedEnv,
    box_pos: np.ndarray,
    target_pos: Optional[np.ndarray] = None,
    sensor_noise_scale: float = 0.0,
    seed: int = 0,
    lift_height: float = 0.02,
    grasp_offset: Optional[np.ndarray] = None,
    hover_height: Optional[float] = None,
    object_half_height: Optional[float] = None,
) -> Dict[str, Any]:
    """Grasp the box, close gripper, and perform a light 2 cm lift."""
    ctrl = _ProbeController(env, sensor_noise_scale, seed)
    ik_controller = ctrl.ensure_ik()
    box_pos = np.asarray(box_pos, dtype=np.float64)
    obj_hh = float(object_half_height) if object_half_height is not None else float(box_pos[2])
    if grasp_offset is None:
        grasp_offset = np.array([0.007, 0.0, 0.4 * obj_hh])
    grasp_offset = np.asarray(grasp_offset, dtype=np.float64)
    if hover_height is None:
        hover_height = 0.06 + obj_hh
    if target_pos is None:
        target_pos = box_pos + np.array([0.0, 0.0, 0.22])
    env.reset(box_pos=box_pos, target_pos=target_pos)

    hover = box_pos + np.array([grasp_offset[0], grasp_offset[1], hover_height])
    grasp = box_pos + np.asarray(grasp_offset, dtype=np.float64)
    lift = grasp + np.array([0.0, 0.0, lift_height])

    g_open = float(getattr(ctrl.profile, "gripper_open_ctrl", 0.04))
    g_closed = float(getattr(ctrl.profile, "gripper_closed_ctrl", 0.0))
    q_home = env.base.ctrl_cmd[:7].copy()
    ctrl.goto_joints(q_home, g_target=g_open, phase="hover", max_steps=1)

    # Travel high above the box first, then descend vertically to hover so the
    # open gripper cannot bump the object sideways.
    high = np.array([hover[0], hover[1], box_pos[2] + 0.25])
    ctrl.servo_cart(high, g_target=g_open, phase="hover")
    ctrl.servo_cart(hover, g_target=g_open, phase="hover")
    for _ in range(4):
        ctrl.step_action(np.zeros(8), "hover_hold")

    ctrl.servo_cart(grasp, g_target=g_open, phase="approach")
    for _ in range(4):
        ctrl.step_action(np.zeros(8), "approach_hold")

    # close gripper and hold so fingers squeeze the box
    ctrl.goto_joints(env.base.ctrl_cmd[:7].copy(), g_target=g_closed, phase="grasp_close", max_steps=40)
    for _ in range(20):
        ctrl.step_action(np.zeros(8), "grasp_hold")

    # light lift with closed gripper
    ctrl.servo_cart(lift, g_target=g_closed, phase="lift")
    for _ in range(30):
        ctrl.step_action(np.zeros(8), "lift_hold")

    # release and retreat back to hover
    ctrl.goto_joints(env.base.ctrl_cmd[:7].copy(), g_target=g_open, phase="release", max_steps=40)
    for _ in range(12):
        ctrl.step_action(np.zeros(8), "release_hold")
    ctrl.servo_cart(hover, g_target=g_open, phase="retreat")

    meta = {
        "probe_type": "group_grasp_lift",
        "dt": CTRL_DT,
        "box_pos": [float(x) for x in box_pos],
        "target_pos": [float(x) for x in np.asarray(target_pos)],
        "lift_height": float(lift_height),
        "grasp_offset": [float(x) for x in grasp_offset],
        "hover_height": float(hover_height),
        "object_half_height": float(obj_hh),
        "sensor_noise_scale": sensor_noise_scale,
    }
    return ctrl.rec.finalize(meta)


# ---------------------------------------------------------------------------
# Stage 1: compliance probe (press on top of the closed gripper)
# ---------------------------------------------------------------------------
def probe_press(
    env: ShiftedEnv,
    box_pos: np.ndarray,
    target_pos: Optional[np.ndarray] = None,
    sensor_noise_scale: float = 0.0,
    seed: int = 0,
    hover_height: Optional[float] = None,
    press_increment: float = 0.0015,
    press_steps: int = 10,
    max_press_steps: int = 15,
    object_half_height: Optional[float] = None,
) -> Dict[str, Any]:
    """Close gripper, position above box, and press down in small increments."""
    ctrl = _ProbeController(env, sensor_noise_scale, seed)
    box_pos = np.asarray(box_pos, dtype=np.float64)
    obj_hh = float(object_half_height) if object_half_height is not None else float(box_pos[2])
    g_open = float(getattr(ctrl.profile, "gripper_open_ctrl", 0.04))
    g_closed = float(getattr(ctrl.profile, "gripper_closed_ctrl", 0.0))
    if hover_height is None:
        hover_height = 0.09 + obj_hh
    if target_pos is None:
        target_pos = box_pos + np.array([0.0, 0.0, 0.22])
    env.reset(box_pos=box_pos, target_pos=target_pos)

    # close the gripper at home before moving (g_target=g_closed)
    ctrl.goto_joints(env.base.ctrl_cmd[:7].copy(), g_target=g_closed, phase="close", max_steps=20)

    high = box_pos + np.array([0.0, 0.0, 0.25])
    hover = box_pos + np.array([0.0, 0.0, hover_height])
    ctrl.servo_cart(high, g_target=g_closed, phase="hover")
    ctrl.servo_cart(hover, g_target=g_closed, phase="hover")
    for _ in range(4):
        ctrl.step_action(np.zeros(8), "hover_hold")

    # approach until just above contact with box top (site offset included)
    z_start = 2.0 * obj_hh + 0.028
    approach = np.array([box_pos[0], box_pos[1], z_start])
    ctrl.servo_cart(approach, g_target=g_closed, phase="press_approach", max_steps=120)
    for _ in range(4):
        ctrl.step_action(np.zeros(8), "approach_hold")

    # controlled downward ramps; let the servo run open-loop-ish per increment
    for k in range(1, press_steps + 1):
        target = approach - np.array([0.0, 0.0, press_increment * k])
        ctrl.servo_cart(
            target,
            g_target=g_closed,
            phase="press",
            max_steps=max_press_steps,
            pos_tol=0.0004,
            rot_tol=0.05,
            vel_tol=0.5,
        )
        # stop early if the grip force is already large
        if ctrl.rec.frames[-1]["box_finger_normal_sum"] > 25.0 or ctrl.rec.frames[-1]["box_nonfloor_normal_sum"] > 25.0:
            break

    # retreat
    ctrl.servo_cart(hover, g_target=g_closed, phase="retreat", max_steps=80)

    meta = {
        "probe_type": "group_press",
        "dt": CTRL_DT,
        "box_pos": [float(x) for x in box_pos],
        "target_pos": [float(x) for x in np.asarray(target_pos)],
        "hover_height": float(hover_height),
        "press_increment": float(press_increment),
        "press_steps": int(press_steps),
        "object_half_height": float(obj_hh),
        "sensor_noise_scale": sensor_noise_scale,
    }
    return ctrl.rec.finalize(meta)


# ---------------------------------------------------------------------------
# Stage 1: friction probe (horizontal push on box side)
# ---------------------------------------------------------------------------
def probe_push(
    env: ShiftedEnv,
    box_pos: np.ndarray,
    target_pos: Optional[np.ndarray] = None,
    sensor_noise_scale: float = 0.0,
    seed: int = 0,
    push_axis: int = 1,
    push_sign: float = 1.0,
    start_offset: Optional[float] = None,
    push_increment: float = 0.0015,
    push_steps: int = 30,
    max_push_steps: int = 6,
    object_half_width: Optional[float] = None,
) -> Dict[str, Any]:
    """Close gripper, position beside box, and push horizontally in small ramps."""
    ctrl = _ProbeController(env, sensor_noise_scale, seed)
    box_pos = np.asarray(box_pos, dtype=np.float64)
    if start_offset is None:
        start_offset = (float(object_half_width) + 0.03) if object_half_width is not None else 0.05
    start_offset = float(start_offset)
    if target_pos is None:
        target_pos = box_pos + np.array([0.0, 0.0, 0.22])
    g_open = float(getattr(ctrl.profile, "gripper_open_ctrl", 0.04))
    g_closed = float(getattr(ctrl.profile, "gripper_closed_ctrl", 0.0))
    env.reset(box_pos=box_pos, target_pos=target_pos)

    ctrl.goto_joints(env.base.ctrl_cmd[:7].copy(), g_target=g_closed, phase="close", max_steps=20)

    axis = int(push_axis)
    dir_vec = np.zeros(3)
    dir_vec[axis] = float(push_sign)
    # Start beside the box at box-center height, retracted along -push direction.
    side = box_pos + (-dir_vec) * start_offset
    side[2] = box_pos[2] + 0.002
    high = side.copy()
    high[2] = box_pos[2] + 0.25
    ctrl.servo_cart(high, g_target=g_closed, phase="hover")
    ctrl.servo_cart(side, g_target=g_closed, phase="hover")
    for _ in range(4):
        ctrl.step_action(np.zeros(8), "hover_hold")

    # Contact search: small horizontal ramps toward the box.
    for k in range(1, push_steps + 1):
        target = side + dir_vec * (push_increment * k)
        ctrl.servo_cart(
            target,
            g_target=g_closed,
            phase="push",
            max_steps=max_push_steps,
            pos_tol=0.0004,
            rot_tol=0.05,
            vel_tol=0.5,
        )
        # Stop if box moved noticeably from its initial position (sliding).
        box_now = ctrl.rec.frames[-1]["box_visual_pos"]
        if np.linalg.norm(box_now - box_pos) > 0.012:
            break
        if ctrl.rec.frames[-1]["box_nonfloor_normal_sum"] > 25.0:
            break

    ctrl.servo_cart(side + np.array([0.0, 0.0, 0.05]), g_target=g_closed, phase="retreat", max_steps=80)

    meta = {
        "probe_type": "group_push",
        "dt": CTRL_DT,
        "box_pos": [float(x) for x in box_pos],
        "target_pos": [float(x) for x in np.asarray(target_pos)],
        "push_axis": axis,
        "push_sign": float(push_sign),
        "start_offset": float(start_offset),
        "push_increment": float(push_increment),
        "push_steps": int(push_steps),
        "object_half_width": float(object_half_width) if object_half_width is not None else None,
        "sensor_noise_scale": sensor_noise_scale,
    }
    return ctrl.rec.finalize(meta)


# ---------------------------------------------------------------------------
# CLI helper: run demo probes on nominal + shifted envs
# ---------------------------------------------------------------------------
def _make_env(space_name: str, group_name: str) -> ShiftedEnv:
    from perturb import PRESET_GROUPS, SpaceShift

    spaces = {
        "nominal": SpaceShift(name="nominal"),
        "kp_x0.5": SpaceShift(name="kp_x0.5", actuator_kp_scale=0.5),
        "delay_2": SpaceShift(name="delay_2", action_delay_steps=2),
        "zero_offset_0.05": SpaceShift(
            name="zero_offset_0.05",
            zero_offset=(0.05, -0.05, 0.04, -0.04, 0.03, -0.03, 0.025),
        ),
    }
    return ShiftedEnv(space=spaces[space_name], group=PRESET_GROUPS[group_name])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="logs/probes")
    ap.add_argument("--noise", type=float, default=0.0)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for space_name in ["nominal", "kp_x0.5", "delay_2", "zero_offset_0.05"]:
        env = _make_env(space_name, "nominal")
        trace = probe_space(env, sensor_noise_scale=args.noise, seed=0)
        path = outdir / f"space_{space_name}.npz"
        save_probe_trace(trace, path)
        print(f"saved {path}  frames={len(trace['t'])}")

    box_pos = np.array([0.55, 0.0, 0.03])
    for group_name in ["nominal", "light_slippery", "heavy_rough", "compliant"]:
        env = _make_env("nominal", group_name)
        trace = probe_group_grasp_lift(
            env, box_pos=box_pos, sensor_noise_scale=args.noise, seed=0
        )
        path = outdir / f"group_{group_name}.npz"
        save_probe_trace(trace, path)
        print(f"saved {path}  frames={len(trace['t'])}")

        env = _make_env("nominal", group_name)
        trace = probe_press(
            env, box_pos=box_pos, sensor_noise_scale=args.noise, seed=0
        )
        path = outdir / f"press_{group_name}.npz"
        save_probe_trace(trace, path)
        print(f"saved {path}  frames={len(trace['t'])}")

        env = _make_env("nominal", group_name)
        trace = probe_push(
            env, box_pos=box_pos, sensor_noise_scale=args.noise, seed=0
        )
        path = outdir / f"push_{group_name}.npz"
        save_probe_trace(trace, path)
        print(f"saved {path}  frames={len(trace['t'])}")


if __name__ == "__main__":
    main()
