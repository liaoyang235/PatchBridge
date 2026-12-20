"""Estimators for theta_space and theta_group from probe traces.

All estimators use only observable trace fields (plus the nominal white-box
robot model for gravity/Jacobian computations). Ground-truth shift values are
never used inside estimation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import mujoco
import numpy as np

from native_env import ACTION_SCALE, NativePandaPickCube

GRAVITY = 9.81
NOMINAL_KP = np.array([1000.0, 1000.0, 750.0, 750.0, 300.0, 300.0, 300.0])
NOMINAL_KV = np.array([20.0, 20.0, 4.0, 4.0, 2.0, 2.0, 2.0])
FORCE_LIMITS = np.array([100.0, 100.0, 100.0, 100.0, 12.0, 12.0, 12.0])


# ---------------------------------------------------------------------------
# Stage 0: theta_space
# ---------------------------------------------------------------------------
def estimate_action_delay(trace: Dict[str, Any], max_delay: int = 6) -> int:
    """Identify integer action delay from ctrl_cmd increments vs sent actions."""
    act = np.asarray(trace["action_sent"], dtype=np.float64)  # (T, 8)
    ctrl = np.asarray(trace["ctrl_cmd"], dtype=np.float64)  # (T, 8)
    dctrl = np.vstack([np.zeros((1, 8)), np.diff(ctrl, axis=0)])
    mask = np.abs(act).sum(axis=1) > 1e-9
    if not np.any(mask):
        return 0
    best_lag, best_err = 0, float("inf")
    for lag in range(0, max_delay + 1):
        pred = np.zeros_like(dctrl)
        if lag == 0:
            pred = ACTION_SCALE * act
        else:
            pred[lag:] = ACTION_SCALE * act[:-lag]
        m = mask
        if lag > 0:
            # ignore frames whose action source is before trace start
            m = mask.copy()
            m[:lag] = False
        if not np.any(m):
            continue
        err = float(np.sqrt(np.mean((dctrl[m] - pred[m]) ** 2)))
        if err < best_err:
            best_err, best_lag = err, lag
    return int(best_lag)


def estimate_space(
    trace: Dict[str, Any],
    nominal_kp: np.ndarray = NOMINAL_KP,
    nominal_kv: np.ndarray = NOMINAL_KV,
    force_limits: np.ndarray = FORCE_LIMITS,
) -> Dict[str, Any]:
    """Estimate kp/kv scales, joint zero offsets, and action delay from a space probe."""
    T = len(trace["t"])
    q_enc = np.asarray(trace["q"], dtype=np.float64)[:, :7]
    dq = np.asarray(trace["dq"], dtype=np.float64)[:, :7]
    tau = np.asarray(trace["tau"], dtype=np.float64)[:, :7]
    ctrl = np.asarray(trace["ctrl_cmd"], dtype=np.float64)[:, :7]

    delay = estimate_action_delay(trace)

    kp = np.zeros(7)
    kv = np.zeros(7)
    zero_offset = np.zeros(7)
    for j in range(7):
        # tau_j = kp*(ctrl - q_true) - kv*dq
        #       = kp*(ctrl - q_enc) - kv*dq + kp*off
        X = np.stack([ctrl[:, j] - q_enc[:, j], dq[:, j], np.ones(T)], axis=1)
        y = tau[:, j]
        mask = np.abs(y) < 0.98 * float(np.asarray(force_limits)[j])
        if mask.sum() < 10:
            mask = np.ones(T, dtype=bool)
        coef, *_ = np.linalg.lstsq(X[mask], y[mask], rcond=None)
        kp_j = float(coef[0])
        if abs(kp_j) < 1e-3:
            kp_j = float(nominal_kp[j])
            coef[2] = 0.0
        kp[j] = kp_j
        kv[j] = float(-coef[1])
        zero_offset[j] = float(coef[2] / kp_j)
    # kv is weakly identifiable at 50 Hz for low-damping joints; shrink noisy
    # estimates toward nominal (ridge prior).
    kv_scale_raw = kv / nominal_kv
    # empirical shrinkage: keep within [0.5, 2.0] and blend 50/50 with nominal
    kv_scale = 1.0 + 0.5 * (np.clip(kv_scale_raw, 0.0, 3.0) - 1.0)
    kv_scale = np.clip(kv_scale, 0.5, 2.0)
    kp_scale = kp / nominal_kp

    # torque model fit residual RMS
    pred = np.stack(
        [
            kp[j] * (ctrl[:, j] - q_enc[:, j]) + kv[j] * dq[:, j] + kp[j] * zero_offset[j]
            for j in range(7)
        ],
        axis=1,
    )
    rms = float(np.sqrt(np.mean((tau - pred) ** 2)))
    return {
        "action_delay_steps": delay,
        "kp": kp.tolist(),
        "kv": kv.tolist(),
        "kp_scale": kp_scale.tolist(),
        "kv_scale": kv_scale.tolist(),
        "zero_offset": zero_offset.tolist(),
        "torque_fit_rms": rms,
        "obs_noise_std": 0.0,  # not identifiable from this probe
        "target_obs_offset": [0.0, 0.0, 0.0],  # requires vision/target calibration
    }


# ---------------------------------------------------------------------------
# Stage 1 helpers: nominal model gravity / Jacobian
# ---------------------------------------------------------------------------
class _ArmModel:
    def __init__(self, robot_profile=None, model=None):
        if robot_profile is None and model is None:
            self.env = NativePandaPickCube()
            self.model = self.env.model
            from robot_envs.profiles import get_profile
            profile = get_profile("panda")
        else:
            from robot_envs.profiles import get_profile
            profile = robot_profile if hasattr(robot_profile, "arm_joints") else get_profile(robot_profile or "panda")
            if model is None:
                self.env = profile.make_env()
                model = self.env.model
            self.model = model
        self.profile = profile
        self.data = mujoco.MjData(self.model)
        self.site = self.model.site(profile.gripper_site).id
        self.arm_qadr = np.array(
            [self.model.jnt_qposadr[self.model.joint(j).id] for j in profile.arm_joints[:7]],
            dtype=int,
        )
        self.arm_dof = np.array(
            [self.model.jnt_dofadr[self.model.joint(j).id] for j in profile.arm_joints[:7]],
            dtype=int,
        )
        self.finger_qadr = np.array(
            [self.model.jnt_qposadr[self.model.joint(j).id] for j in profile.finger_joints[:2]],
            dtype=int,
        )
        try:
            self.home_qpos = np.array(self.model.keyframe("home").qpos, dtype=np.float64)
        except Exception:
            self.home_qpos = np.zeros(self.model.nq, dtype=np.float64)

    def bias_and_jac(self, q7: np.ndarray, q_fingers: Optional[np.ndarray] = None):
        d = self.data
        d.qpos[:] = self.home_qpos
        d.qvel[:] = 0.0
        d.qpos[self.arm_qadr] = q7
        if q_fingers is not None:
            d.qpos[self.finger_qadr] = q_fingers
        mujoco.mj_forward(self.model, d)
        bias = d.qfrc_bias[self.arm_dof].copy()
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, d, jacp, jacr, self.site)
        return bias, jacp[:, self.arm_dof].copy(), jacr[:, self.arm_dof].copy()


def _phase_last_frames(trace: Dict[str, Any], phase: str, n: int = 5) -> np.ndarray:
    ph = np.asarray(trace["phase"])
    idx = np.where(ph == phase)[0]
    if len(idx) == 0:
        raise ValueError(f"phase '{phase}' not found in trace")
    return idx[-n:]


def _space_correct(trace: Dict[str, Any], space_est: Optional[Dict[str, Any]]):
    q = np.asarray(trace["q"], dtype=np.float64)
    if space_est is not None:
        off = np.asarray(space_est.get("zero_offset", np.zeros(7)), dtype=np.float64)
        q = q.copy()
        q[:, :7] -= off
    return q


# ---------------------------------------------------------------------------
# Stage 1: theta_group
# ---------------------------------------------------------------------------
def estimate_group(
    grasp_trace: Dict[str, Any],
    press_trace: Optional[Dict[str, Any]] = None,
    push_trace: Optional[Dict[str, Any]] = None,
    space_est: Optional[Dict[str, Any]] = None,
    arm: Optional[_ArmModel] = None,
) -> Dict[str, Any]:
    if arm is None:
        arm = _ArmModel()
    q_all = _space_correct(grasp_trace, space_est)
    tau = np.asarray(grasp_trace["tau"], dtype=np.float64)
    box_pos = np.asarray(grasp_trace["box_visual_pos"], dtype=np.float64)
    site_pos = np.asarray(grasp_trace["site_pos"], dtype=np.float64)
    finger_force = np.asarray(grasp_trace["box_finger_normal_sum"], dtype=np.float64)
    ph = np.asarray(grasp_trace["phase"])

    # ----- grip force (max during grasp_close/grasp_hold) -----
    grip_mask = np.isin(ph, ["grasp_close", "grasp_hold", "lift", "lift_hold"])
    grip_force = float(np.max(finger_force[grip_mask])) if np.any(grip_mask) else 0.0

    # ----- slip / lift geometry -----
    idx_g = _phase_last_frames(grasp_trace, "grasp_hold", 5)
    idx_l = _phase_last_frames(grasp_trace, "lift_hold", 5)
    box_z_g = float(np.mean(box_pos[idx_g, 2]))
    box_z_l = float(np.mean(box_pos[idx_l, 2]))
    site_z_g = float(np.mean(site_pos[idx_g, 2]))
    site_z_l = float(np.mean(site_pos[idx_l, 2]))
    box_dz = box_z_l - box_z_g
    site_dz = site_z_l - site_z_g
    slip_ratio = float(np.clip(1.0 - box_dz / max(site_dz, 1e-3), 0.0, 1.5))
    lifted = bool(box_dz > 0.005)

    # ----- mass from static torque residual at lift_hold -----
    mass_kg = None
    mass_raw = None
    mass_conf = 0.0
    try:
        i_l = idx_l[-1]
        q7 = q_all[i_l, :7]
        qf = q_all[i_l, 7:9]
        bias, jacp, _ = arm.bias_and_jac(q7, qf)
        r = tau[i_l, :7] - bias
        # unit downward force at site -> joint torque = Jp^T [0,0,-1] = -Jp[2]
        term = -jacp[2, :]
        denom = float(term @ term)
        if denom > 1e-8:
            force_z = float((r @ term) / denom)  # signed projection (N)
            mass_est = abs(force_z) / GRAVITY
            mass_raw = mass_est
            resid = float(np.linalg.norm(r - force_z * term))
            tl = float(np.linalg.norm(r)) + 1e-9
            if box_dz > 0.0005 and grip_force > 0.5 and mass_est > 0.02:
                mass_kg = mass_est
                mass_conf = float(max(0.0, 1.0 - resid / tl))
    except Exception:
        pass

    # ----- friction ratio from push probe -----
    push_ratio = None
    push_box_disp = None
    if push_trace is not None:
        pph = np.asarray(push_trace["phase"])
        pbox = np.asarray(push_trace["box_visual_pos"], dtype=np.float64)
        pforce = np.asarray(push_trace["box_nonfloor_normal_sum"], dtype=np.float64)
        p_start = pbox[0].copy()
        pdisp = np.linalg.norm(pbox - p_start, axis=1)
        moving = (pph == "push") & (pdisp > 0.003)
        push_box_disp = float(np.max(pdisp))
        if mass_kg is not None and mass_kg > 1e-4:
            if np.any(moving):
                f_slide = float(np.median(pforce[moving]))
            else:
                # barely moved: use peak force while in push phase
                pm = pph == "push"
                f_slide = float(np.max(pforce[pm])) if np.any(pm) else 0.0
            push_ratio = float(f_slide / (mass_kg * GRAVITY))
        # if box shot away (very low friction), ratio floor is tiny
        if push_box_disp > 0.05:
            push_ratio = 0.0 if push_ratio is None else min(push_ratio, 0.05)

    # ----- contact stiffness from press probe -----
    stiffness = None
    press_force_max = None
    if press_trace is not None:
        pr_ph = np.asarray(press_trace["phase"])
        pr_f = np.asarray(press_trace["box_finger_normal_sum"], dtype=np.float64)
        pr_f = np.maximum(pr_f, np.asarray(press_trace["box_nonfloor_normal_sum"], dtype=np.float64))
        pr_z = np.asarray(press_trace["site_pos"], dtype=np.float64)[:, 2]
        contact = (pr_ph == "press") & (pr_f > 0.5)
        press_force_max = float(np.max(pr_f)) if len(pr_f) else 0.0
        if contact.sum() >= 4:
            # robust slope: dF/dz after contact (negative slope)
            A = np.stack([pr_z[contact], np.ones(contact.sum())], axis=1)
            coef, *_ = np.linalg.lstsq(A, pr_f[contact], rcond=None)
            stiffness = float(abs(coef[0]))

    return {
        "mass_kg": mass_kg,
        "mass_raw_kg": mass_raw,
        "mass_confidence": mass_conf,
        "grip_force_N": grip_force,
        "lifted": lifted,
        "box_dz": float(box_dz),
        "site_dz": float(site_dz),
        "slip_ratio": slip_ratio,
        "friction_ratio": push_ratio,
        "push_box_disp": push_box_disp,
        "stiffness_N_per_m": stiffness,
        "press_force_max_N": press_force_max,
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--probes_dir", default="logs/probes")
    args = ap.parse_args()
    d = Path(args.probes_dir)
    print("=== space estimates ===")
    for name in ["nominal", "kp_x0.5", "delay_2", "zero_offset_0.05"]:
        with np.load(d / f"space_{name}.npz", allow_pickle=False) as z:
            tr = {k: z[k] for k in z.files}
        tr["meta"] = json.loads(str(tr.pop("meta_json")))
        est = estimate_space(tr)
        print(name, {k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in est.items() if k in ("action_delay_steps", "kp_scale", "zero_offset", "torque_fit_rms")})
    print("=== group estimates ===")
    from probes import load_probe_trace

    for name in ["nominal", "light_slippery", "heavy_rough", "compliant"]:
        g = load_probe_trace(d / f"group_{name}.npz")
        pr = load_probe_trace(d / f"press_{name}.npz")
        pu = load_probe_trace(d / f"push_{name}.npz")
        est = estimate_group(g, pr, pu)
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in est.items()})
