#!/usr/bin/env python
"""Genesis-side online test-time adaptation experiment.

Starts from the MuJoCo-trained base policy and performs calibration directly
against Genesis Physics (no MuJoCo-adapted policy weights are loaded):

  1) active low-amplitude space probe in Genesis (fine probe timestep) +
     torque regression -> theta_space = (kp_scale, zero_offset, action delay);
  2) observation-pipeline calibration from canonical-station realistic sensor
     samples -> additive object-pose observation bias;
  3) analytic calibration-to-weight patch compiler (obs bias correction,
     output-row kp compensation) + calibrated encoder zero-offset;
  4) verify-before-accept with a strict pooled confirmation split (3 seeds x
     20 episodes = 60; >=5% success gain with >=3 net wins and no >1 cm
     mean-error regression, or >=2 cm error gain without success loss),
     followed by unified multi-round candidate search (18 arm/gripper gain/bias,
     hidden-layer, and group-patch candidates); optional component ablation
     evaluation via --eval-ablations.

Run one Genesis process at a time (or a few with memory monitoring):
  /data1/ly/venv_genesis/bin/python src/cross_engine_genesis_online.py \
      --robot xarm7 --episodes 20 --seeds 0,1,2 \
      --out logs/cross_engine_genesis_online_xarm7.json
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import types
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from agent.observation import EncoderFK, realistic_obs
from cross_engine_genesis import GenesisPickCubeEnv
from cross_engine_genesis_agent import (
    _make_fake_env,
    _sync_fake_object,
    evaluate_policy_genesis,
    _policy_paths,
    resolve_scenario,
)
from estimators import _ArmModel, estimate_group, estimate_space
from patch_compiler import (
    apply_hidden_layer_gain,
    apply_obs_bias_correction,
    apply_output_bias_shift,
    apply_output_row_gain,
    compile_group_patch,
    compile_space_patch,
)
from policy_model import load_policy, save_policy
from perturb import ObjectSpec
from probes import probe_group_grasp_lift, probe_press, probe_push, probe_space
from robot_envs.profiles import get_profile


class _ProbeData:
    def __init__(self, model):
        self.qpos = np.zeros(model.nq, dtype=np.float64)
        self.qvel = np.zeros(model.nv, dtype=np.float64)
        self.actuator_force = np.zeros(model.nu, dtype=np.float64)
        self.site_xpos = np.zeros((model.nsite, 3), dtype=np.float64)
        self.site_xmat = np.zeros((model.nsite, 9), dtype=np.float64)
        self.xpos = np.zeros((model.nbody, 3), dtype=np.float64)
        self.xquat = np.zeros((model.nbody, 4), dtype=np.float64)
        self.ncon = 0
        self.contact = []


class _ProbeBase:
    def __init__(self, probe_env):
        self._env = probe_env
        self.model = probe_env.gen.mj_model
        self.data = mujoco.MjData(self.model)
        self.robot_profile = probe_env.gen.profile
        self.obj_body = probe_env.gen.obj_body
        self.gripper_site = probe_env.gen.gripper_site
        self.robot_qposadr = np.concatenate([
            probe_env.gen.arm_jnt_qposadr, probe_env.gen.drv_qposadr
        ]).astype(int)
        self.ctrl_cmd = probe_env.gen.ctrl_cmd


class GenesisProbeEnv:
    """MuJoCo-probes compatibility view over GenesisPickCubeEnv (sensor-only)."""

    def __init__(self, gen_env: GenesisPickCubeEnv):
        self.gen = gen_env
        self.model = gen_env.mj_model
        self.robot_profile = gen_env.profile
        self.profile = gen_env.profile
        self._zero_offset_obs = np.asarray(gen_env.zero_offset, dtype=np.float64).copy()
        gen_env.record_full_qpos = True
        self.base = _ProbeBase(self)
        self.sync()

    def sync(self):
        g = self.gen
        d = self.base.data
        if getattr(g, "_last_substep_qpos", None) is not None:
            # Align sensor q/dq with the pre-step state used to compute the last
            # actuator force; Genesis integrates servo terms explicitly.
            q = np.asarray(g._last_substep_qpos, dtype=np.float64)
            v = np.asarray(g._last_substep_v, dtype=np.float64)
        else:
            q = np.asarray(g.entity.get_qpos(), dtype=np.float64)
            v = np.asarray(g.entity.get_dofs_velocity(), dtype=np.float64)
        d.qpos[:] = q
        d.qvel[:] = v
        # Real MjData gives probes / Cartesian servo valid kinematics and Jacobians
        # from the Genesis state; contact forces still come from Genesis below.
        mujoco.mj_forward(self.model, d)
        d.actuator_force[:] = np.asarray(g.last_actuator_force, dtype=np.float64)
        self.base.ctrl_cmd = g.ctrl_cmd

    def contact_summary(self):
        """Return (n_box_contacts, normal_total, normal_finger, normal_nonfloor)
        using Genesis' live contact forces (same semantics as MuJoCo read_sensors)."""
        g = self.gen
        try:
            c = g.entity.get_contacts()
        except Exception:
            return 0, 0.0, 0.0, 0.0
        if not c or c.get("force_a") is None or c.get("force_b") is None:
            return 0, 0.0, 0.0, 0.0
        def _arr(x):
            if hasattr(x, "detach"):
                x = x.detach().cpu().numpy()
            return np.asarray(x)
        la = _arr(c["link_a"]).astype(int).reshape(-1)
        lb = _arr(c["link_b"]).astype(int).reshape(-1)
        fa = _arr(c["force_a"]).reshape(-1, 3)
        fb = _arr(c["force_b"]).reshape(-1, 3)
        normal = _arr(c["normal"]).reshape(-1, 3) if c.get("normal") is not None else None
        box_lid = int(g.links["box"].idx)
        link_names = {int(l.idx): str(l.name) for l in g.entity.links}
        world_lid = next((i for i, n in link_names.items() if n == "world"), 0)
        grip_links = {i for i, n in link_names.items()
                      if any(t in n.lower() for t in ("finger", "hand", "gripper", "pad"))}
        if not grip_links:
            grip_links = {i for i in link_names if i not in (world_lid, box_lid)}
        n_box = 0
        total = 0.0
        fingers = 0.0
        nonfloor = 0.0
        for i in range(len(la)):
            if la[i] == box_lid:
                other = int(lb[i]); f = fa[i]
            elif lb[i] == box_lid:
                other = int(la[i]); f = fb[i]
            else:
                continue
            n_box += 1
            fn = float(np.linalg.norm(f))
            if normal is not None and i < len(normal):
                nn = float(np.linalg.norm(normal[i]))
                if nn > 1e-9:
                    fn = abs(float(np.dot(f, normal[i])) / nn)
            total += fn
            if other != world_lid:
                nonfloor += fn
                if other in grip_links:
                    fingers += fn
        return n_box, total, fingers, nonfloor

    def reset(self, box_pos=None, target_pos=None, target_quat=None, **kwargs):
        obs = self.gen.reset(box_pos=box_pos, target_pos=target_pos, target_quat=target_quat)
        self.sync()
        return obs

    def step(self, action):
        err, obs = self.gen.step(action)
        self.sync()
        return types.SimpleNamespace(
            obs=obs, reward=0.0, done=False, metrics={"pos_err": float(err)}
        )


class SensorView:
    """Deployable realistic observation pipeline (same as native evaluation)."""

    def __init__(self, env: GenesisPickCubeEnv, scenario, profile):
        self.env = env
        self.profile = profile
        self.fk = EncoderFK(env.mj_model, profile)
        self.fake_env = _make_fake_env(env)
        self.obs_bias = np.asarray(getattr(scenario, "obs_bias", (0.0, 0.0, 0.0)), dtype=np.float64)
        self.obs_noise_std = float(getattr(scenario, "obs_noise_std", 0.0))
        self.target_obs_offset = getattr(scenario.space_shift, "target_obs_offset", None)

    def observe(self, obs_true, rng, encoder_offset_correction=None):
        self.fake_env.base.target_pos = self.env.target_pos
        self.fake_env.base.target_quat = self.env.target_quat
        _sync_fake_object(self.fake_env, obs_true)
        return realistic_obs(
            self.fake_env, obs_true, self.obs_bias, self.obs_noise_std, rng, self.fk,
            target_obs_offset=self.target_obs_offset,
            encoder_offset_correction=encoder_offset_correction,
        )


def _result_score(res):
    """Success rate with a smooth near-success tie-breaker."""
    succ = float(res.get("success_final_0.05", 0.0))
    rows = res.get("results", [])
    if not rows:
        return succ
    near = float(np.mean([np.exp(-float(r["final_err"]) / 0.05) for r in rows]))
    return succ + 0.05 * near


def _compact_result(res):
    return {
        "success_final_0.05": res["success_final_0.05"],
        "mean_final_err": res["mean_final_err"],
        "mean_best_err": res.get("mean_best_err"),
        "per_seed": res.get("per_seed"),
        "results": res.get("results"),
    }


def _accept_candidate(
    cand_confirm,
    ref_confirm,
    *,
    min_success_gain: float = 0.05,
    min_err_gain: float = 0.02,
    max_err_regress: float = 0.01,
    min_error_only_success: float = 0.25,
):
    """Strict pooled confirmation acceptance rule.

    Returns (accepted, detail). A candidate must either:
      * gain at least ``min_success_gain`` success rate AND at least the
        corresponding minimum number of net winning episodes (>=2), without
        materially worsening mean final error; or
      * keep success non-decreasing, reach >= ``min_error_only_success``, and
        improve mean final error by at least ``min_err_gain``.
    """
    cs = float(cand_confirm.get("success_final_0.05", 0.0))
    rs = float(ref_confirm.get("success_final_0.05", 0.0))
    ce = float(cand_confirm.get("mean_final_err", float("nan")))
    re = float(ref_confirm.get("mean_final_err", float("nan")))
    success_gain = cs - rs
    err_gain = re - ce if np.isfinite(ce) and np.isfinite(re) else -float("inf")
    crows = cand_confirm.get("results") or []
    rrows = ref_confirm.get("results") or []
    net_wins = None
    if len(crows) == len(rrows) and len(crows) > 0:
        try:
            net_wins = int(sum(bool(r["success"]) for r in crows)
                           - sum(bool(r["success"]) for r in rrows))
        except (KeyError, TypeError):
            net_wins = None
    n = len(crows) if len(crows) == len(rrows) and crows else 0
    if net_wins is None and n > 0:
        net_wins = int(round(success_gain * n))
    required_wins = max(2, int(np.ceil(min_success_gain * max(n, 1) - 1e-9))) if n > 0 else 2
    primary = (
        success_gain >= min_success_gain - 1e-9
        and (net_wins is None or net_wins >= required_wins)
        and err_gain >= -max_err_regress
    )
    secondary = (
        success_gain >= -1e-9
        and err_gain >= min_err_gain
        and cs >= min_error_only_success
    )
    accepted = bool(primary or secondary)
    if primary:
        reason = "success_gain"
    elif secondary:
        reason = "error_gain"
    else:
        reason = "insufficient_gain"
    return accepted, {
        "reason": reason,
        "success_gain": float(success_gain),
        "err_gain": float(err_gain),
        "net_success_wins": int(net_wins) if net_wins is not None else None,
        "required_wins": int(required_wins),
        "confirm_episodes": int(n),
    }


def robot_base_policy_paths():
    """Map robot profile name -> its MuJoCo-trained base policy path."""
    from agent.scenarios import build_robot_assets_suite
    out = {"panda": str(ROOT / "logs/exported_policy/base_20m/policy.pt")}
    for sc in build_robot_assets_suite():
        rid = getattr(sc, "robot_id", None)
        pp = getattr(sc, "policy_path", None)
        if rid and pp:
            pp = Path(pp)
            out[rid] = str(pp if pp.is_absolute() else ROOT / pp)
    return out


def unified_candidates():
    """Unified candidate edit families (identical for every robot)."""
    arm_all_bias_pos = [
        {"op": "output_bias_shift", "action_index": j, "bias_delta": 0.05}
        for j in range(7)
    ]
    arm_all_bias_neg = [
        {"op": "output_bias_shift", "action_index": j, "bias_delta": -0.05}
        for j in range(7)
    ]
    arm_gain_low = [
        {"op": "output_row_gain", "action_index": j, "gain": 0.92}
        for j in range(7)
    ]
    arm_gain_high = [
        {"op": "output_row_gain", "action_index": j, "gain": 1.08}
        for j in range(7)
    ]
    return [
        ("grip_gain_1.20", [{"op": "output_row_gain", "action_index": 7, "gain": 1.20}]),
        ("grip_gain_1.45_bias_-0.15", [
            {"op": "output_row_gain", "action_index": 7, "gain": 1.45},
            {"op": "output_bias_shift", "action_index": 7, "bias_delta": -0.15},
        ]),
        ("grip_gain_1.70_bias_-0.20", [
            {"op": "output_row_gain", "action_index": 7, "gain": 1.70},
            {"op": "output_bias_shift", "action_index": 7, "bias_delta": -0.20},
        ]),
        ("arm_gain_0.92", arm_gain_low),
        ("arm_gain_1.08", arm_gain_high),
        ("arm_gain_1.25", [
            {"op": "output_row_gain", "action_index": j, "gain": 1.25} for j in range(7)
        ]),
        ("arm_gain_1.40", [
            {"op": "output_row_gain", "action_index": j, "gain": 1.40} for j in range(7)
        ]),
        ("arm_bias_+0.05", arm_all_bias_pos),
        ("arm_bias_-0.05", arm_all_bias_neg),
        ("hidden1_gain_1.05", [{"op": "hidden_layer_gain", "layer_index": 1, "gain": 1.05}]),
        ("hidden1_gain_0.95", [{"op": "hidden_layer_gain", "layer_index": 1, "gain": 0.95}]),
        # Unified group-patch families mirrored from compile_group_patch heuristics:
        # heavy/slip squeeze (+bias), compliant softer/firmer grip, slippery arm boost.
        ("group_heavy_grip_1.50_bias_+0.15", [
            {"op": "output_row_gain", "action_index": 7, "gain": 1.50},
            {"op": "output_bias_shift", "action_index": 7, "bias_delta": 0.15},
        ]),
        ("group_heavy_grip_1.30_bias_+0.10", [
            {"op": "output_row_gain", "action_index": 7, "gain": 1.30},
            {"op": "output_bias_shift", "action_index": 7, "bias_delta": 0.10},
        ]),
        ("group_compliant_grip_0.78_bias_+0.12", [
            {"op": "output_row_gain", "action_index": 7, "gain": 0.78},
            {"op": "output_bias_shift", "action_index": 7, "bias_delta": 0.12},
        ]),
        ("group_compliant_grip_1.20_bias_-0.25", [
            {"op": "output_row_gain", "action_index": 7, "gain": 1.20},
            {"op": "output_bias_shift", "action_index": 7, "bias_delta": -0.25},
        ]),
        ("group_slip_arm_1.25_grip_1.10_bias_-0.15", [
            {"op": "output_row_gain", "action_index": j, "gain": 1.25} for j in range(7)
        ] + [
            {"op": "output_row_gain", "action_index": 7, "gain": 1.10},
            {"op": "output_bias_shift", "action_index": 7, "bias_delta": -0.15},
        ]),
        ("group_grip_bias_+0.20", [
            {"op": "output_bias_shift", "action_index": 7, "bias_delta": 0.20},
        ]),
        ("group_grip_bias_+0.10", [
            {"op": "output_bias_shift", "action_index": 7, "bias_delta": 0.10},
        ]),
    ]


def adaptive_group_candidates(theta_group, nominal=None):
    """Generate unity, theta_group-conditioned edit candidates (ops format).

    Instead of accepting a single fixed group heuristic, add a small set of
    physically parameterized group edits that the normal search/confirm loop
    can select from on the same search split.
    """
    if not theta_group:
        return []
    nominal = nominal or GROUP_NOMINAL_FEATURES
    mass = theta_group.get("mass_kg")
    friction = theta_group.get("friction_ratio")
    stiff = theta_group.get("stiffness_N_per_m")
    slip = theta_group.get("slip_ratio")
    mass_ratio = float(mass) / nominal["mass_kg"] if mass is not None and nominal["mass_kg"] > 0 else 1.0
    friction_rel = (float(friction) / nominal["friction_ratio"]
                    if friction is not None and nominal["friction_ratio"] > 0 else 1.0)
    stiff_rel = (float(stiff) / nominal["stiffness_N_per_m"]
                 if stiff is not None and nominal["stiffness_N_per_m"] > 0 else 1.0)
    slip_val = float(slip) if slip is not None else 0.0

    out = []

    def add(name, arm_gain=1.0, grip_gain=1.0, grip_bias=0.0):
        ops = []
        if arm_gain > 1.02:
            ops.extend({"op": "output_row_gain", "action_index": j,
                        "gain": float(np.clip(arm_gain, 1.0, 1.5))} for j in range(7))
        if grip_gain > 1.02:
            ops.append({"op": "output_row_gain", "action_index": 7,
                        "gain": float(np.clip(grip_gain, 1.0, 2.5))})
        if abs(grip_bias) > 0.01:
            ops.append({"op": "output_bias_shift", "action_index": 7,
                        "bias_delta": float(np.clip(grip_bias, -0.4, 0.3))})
        if ops:
            out.append((name, ops))

    if stiff is not None and stiff_rel < 0.4:
        c_factor = float(np.clip((0.4 - stiff_rel) / 0.4, 0.0, 1.0))
        add("adapt_compliant_compiled", grip_bias=-0.30 * c_factor)
        add("adapt_compliant_g080_b+0.12", grip_gain=0.80, grip_bias=0.12)
        add("adapt_compliant_g120_b-0.25", grip_gain=1.20, grip_bias=-0.25)
        add("adapt_compliant_b+0.20", grip_bias=0.20)
    elif mass_ratio > 2.5 or slip_val > 0.45:
        if mass_ratio > 2.5:
            mg = 1.0 + 0.125 * min(max(mass_ratio - 1.0, 0.0), 4.0)
            add("adapt_heavy_compiled", grip_gain=mg, grip_bias=0.15)
            add("adapt_heavy_b-0.15", grip_gain=mg, grip_bias=-0.15)
            add("adapt_heavy_g145_b-0.15", grip_gain=1.45, grip_bias=-0.15)
        if slip_val > 0.45:
            sg = 1.0 + 0.25 * float(np.clip((slip_val - 0.45) / 0.55, 0.0, 1.0))
            add("adapt_slip_arm125_grip_b-0.15", arm_gain=1.25, grip_gain=sg, grip_bias=-0.15)
            add("adapt_slip_grip_only", grip_gain=sg)
    if friction is not None and friction_rel < 0.75:
        f_factor = float(np.clip((0.75 - friction_rel) / 0.5, 0.0, 1.0))
        arm_gain = float(np.clip(1.0 + 0.40 * f_factor, 1.0, 1.5))
        grip_bias = float(np.clip(-0.20 * f_factor, -0.3, 0.2))
        add("adapt_light_compiled", arm_gain=arm_gain, grip_bias=grip_bias)
        add("adapt_light_armcalc_b-0.15", arm_gain=arm_gain, grip_bias=-0.15)
        add("adapt_light_arm1_b-0.10", arm_gain=1.0, grip_bias=-0.10)

    # deduplicate by op signature and cap length
    seen = set()
    unique = []
    for name, ops in out:
        sig = tuple((o["op"], o.get("action_index"), round(float(o.get("gain", o.get("bias_delta", 0.0))), 6)) for o in ops)
        if sig in seen:
            continue
        seen.add(sig)
        unique.append((name, ops))
    return unique[:8]


def apply_candidate_ops(base_policy, ops):
    p = copy.deepcopy(base_policy)
    edits = []
    for op in ops:
        kind = op["op"]
        if kind == "output_row_gain":
            edits.append(apply_output_row_gain(
                p, int(op["action_index"]), float(op["gain"]), label="online_search_arm_gain",
                description="online candidate output row gain",
            ))
        elif kind == "output_bias_shift":
            edits.append(apply_output_bias_shift(
                p, int(op["action_index"]), float(op["bias_delta"]), label="online_search_arm_bias",
                description="online candidate output bias shift",
            ))
        elif kind == "hidden_layer_gain":
            edits.append(apply_hidden_layer_gain(
                p, int(op["layer_index"]), float(op["gain"]), label="online_search_hidden_gain",
                description="online candidate hidden-layer gain",
            ))
        else:
            raise ValueError(f"unknown candidate op {kind}")
    return p, edits


GROUP_NOMINAL_FEATURES = {
    "mass_kg": 0.097,
    "friction_ratio": 0.916,
    "stiffness_N_per_m": 6825.0,
    "slip_ratio": 0.056,
}


def calibrate_group_genesis(
    probe_view: GenesisProbeEnv,
    env: GenesisPickCubeEnv,
    scenario,
    profile,
    object_half_height: float,
    theta_space: dict,
    box_pos=None,
) -> dict:
    """Active grasp/press/push group probe in Genesis + theta_group estimate."""
    obj_spec = getattr(scenario, "object_spec", None)
    half_width = float(obj_spec.half_extent(1)) if obj_spec is not None else 0.02
    if box_pos is None:
        box_pos = np.array(
            [float(profile.canonical_box_x), 0.0, float(object_half_height)],
            dtype=np.float64,
        )
    sensor_noise = float(getattr(scenario, "sensor_noise", 0.0) or 0.0)
    traces = {}
    probe_errors = {}
    calls = [
        ("grasp", lambda: probe_group_grasp_lift(
            probe_view, box_pos=box_pos, sensor_noise_scale=sensor_noise,
            object_half_height=object_half_height,
        )),
        ("press", lambda: probe_press(
            probe_view, box_pos=box_pos, sensor_noise_scale=sensor_noise,
            object_half_height=object_half_height,
        )),
        ("push", lambda: probe_push(
            probe_view, box_pos=box_pos, sensor_noise_scale=sensor_noise,
            object_half_width=half_width,
        )),
    ]
    for kind, fn in calls:
        try:
            traces[kind] = fn()
        except Exception as exc:
            traces[kind] = None
            probe_errors[kind] = f"{type(exc).__name__}: {exc}"
    grasp = traces.get("grasp")
    if grasp is None:
        return {"theta_group": None, "probe_errors": probe_errors,
                "probe_frames": {}}
    arm = _ArmModel(profile, env.mj_model)
    est = estimate_group(
        grasp,
        traces.get("press"),
        traces.get("push"),
        space_est=theta_space,
        arm=arm,
    )
    return {
        "theta_group": est,
        "probe_errors": probe_errors,
        "probe_frames": {
            k: int(len(v["t"])) for k, v in traces.items() if v is not None
        },
        "probe_sensor_noise": sensor_noise,
    }


def online_calibrate(
    env: GenesisPickCubeEnv,
    sensor: SensorView,
    scenario,
    profile,
    probe_env: GenesisPickCubeEnv = None,
    object_half_height: float = 0.03,
    search_seeds=None,
    confirm_seeds=None,
    search_episodes: int = 8,
    confirm_episodes: int = 20,
    holdout_seeds=None,
    holdout_episodes: int = 10,
    use_holdout_validation: bool = False,
    max_search_rounds: int = 2,
    min_success_gain: float = 0.05,
    min_err_gain: float = 0.02,
    max_err_regress: float = 0.01,
    use_group_calibration: bool = False,
    group_calibration_fn=None,
    verbose: bool = True,
):
    """Unified Genesis-side online calibration + multi-round policy search."""
    t0 = time.time()
    # ---- 1) space system identification via active joint/gripper probe ----
    p_env = probe_env if probe_env is not None else env
    probe_view = GenesisProbeEnv(p_env)
    # Uniform model-based probe amplitude: excite each joint without saturating
    # its actuator force limit (uses nominal MJCF gain/limit, not ground-truth shift).
    amp = 0.35 * env.nominal_arm_force_limits / np.maximum(env.nominal_arm_kp, 1e-9)
    amp = np.clip(amp, 0.003, 0.06)
    trace = probe_space(probe_view, step_amp=amp, chirp_amp=0.5 * amp)
    theta_space = estimate_space(
        trace,
        nominal_kp=env.nominal_arm_kp,
        nominal_kv=env.nominal_arm_kv,
        force_limits=env.nominal_arm_force_limits,
    )
    if verbose:
        print("[online] theta_space:", {
            k: theta_space[k] for k in ("kp_scale", "zero_offset", "torque_fit_rms", "action_delay_steps")
        }, flush=True)

    # ---- 2) observation bias calibration at the known canonical station ----
    canonical_box = np.array(
        [float(profile.canonical_box_x), 0.0, float(object_half_height)], dtype=np.float64
    )
    canonical_target = np.asarray(profile.canonical_target, dtype=np.float64)
    estimates = []
    for k in range(4):
        obs_true = env.reset(box_pos=canonical_box, target_pos=canonical_target)
        rng = np.random.default_rng(7000 + k)
        obs = sensor.observe(obs_true, rng, encoder_offset_correction=None)
        estimates.append(np.asarray(obs[9:12], dtype=np.float64) - canonical_box)
    obs_bias_est = np.mean(estimates, axis=0)
    if verbose:
        print("[online] obs_bias_est:", np.round(obs_bias_est, 5).tolist(), flush=True)

    # ---- 3) analytic calibration-to-weight patch compilation ----
    base_policy = load_policy(getattr(scenario, "policy_path", None) or "logs/exported_policy/base_20m/policy.pt")
    zero_est = np.asarray(theta_space.get("zero_offset", np.zeros(7)), dtype=np.float64)
    encoder_correction = zero_est.copy()
    theta_for_patch = dict(theta_space)
    theta_for_patch["zero_offset"] = [0.0] * 7
    space_policy, space_edits = compile_space_patch(base_policy, theta_for_patch)
    analytic_policy = copy.deepcopy(space_policy)
    edits = list(space_edits)
    raw = np.zeros(66, dtype=np.float64)
    raw[9:12] += obs_bias_est
    raw[46:49] += obs_bias_est
    raw[49:52] -= obs_bias_est
    edits.append(apply_obs_bias_correction(
        analytic_policy, raw, label="observation_box_pose_correction"
    ))
    obs_only_policy = copy.deepcopy(base_policy)
    apply_obs_bias_correction(
        obs_only_policy, raw, label="observation_box_pose_correction_ablation"
    )

    # ---- 3b) active group probing -> theta_group -> analytic group patch ----
    group_info = {"theta_group": None, "probe_errors": {}, "probe_frames": {}}
    group_policy = copy.deepcopy(analytic_policy)
    group_edits = []
    group_candidate_ops = []
    if use_group_calibration:
        try:
            if group_calibration_fn is not None:
                group_info = group_calibration_fn(
                    probe_view, env, scenario, profile,
                    float(object_half_height), theta_space, canonical_box,
                )
            else:
                group_info = calibrate_group_genesis(
                    probe_view, env, scenario, profile,
                    float(object_half_height), theta_space, canonical_box,
                )
            theta_group = group_info.get("theta_group")
            group_candidate_ops = adaptive_group_candidates(theta_group) if theta_group is not None else []
        except Exception as exc:
            group_info = {"theta_group": None, "probe_errors": {"group": f"{type(exc).__name__}: {exc}"}, "probe_frames": {}}
            group_policy = copy.deepcopy(analytic_policy)
            group_edits = []
            group_candidate_ops = []
    if verbose:
        print(
            f"[online] group theta_group={group_info.get('theta_group')} "
            f"adaptive_candidates={[n for n, _ in group_candidate_ops]} "
            f"errors={group_info.get('probe_errors')}",
            flush=True,
        )

    # ---- 4) verification split: search episodes (select) + confirm episodes (accept) ----
    if search_seeds is None:
        search_seeds = [1000, 1001, 1002]
    if confirm_seeds is None:
        confirm_seeds = [2000, 2001, 2002]
    if holdout_seeds is None:
        holdout_seeds = [3000, 3001, 3002, 3003, 3004, 3005]

    def eval_search(policy, corr):
        return evaluate_policy_genesis(
            env, policy, scenario, profile, search_seeds, search_episodes, 150,
            encoder_offset_correction=corr,
        )

    def eval_confirm(policy, corr):
        return evaluate_policy_genesis(
            env, policy, scenario, profile, confirm_seeds, confirm_episodes, 150,
            encoder_offset_correction=corr,
        )

    def eval_holdout(policy, corr):
        return evaluate_policy_genesis(
            env, policy, scenario, profile, holdout_seeds, holdout_episodes, 150,
            encoder_offset_correction=corr,
        )

    base_search = eval_search(base_policy, None)
    patched_search = eval_search(analytic_policy, encoder_correction)
    base_confirm = eval_confirm(base_policy, None)
    patched_confirm = eval_confirm(analytic_policy, encoder_correction)
    space_accepted, space_accept_detail = _accept_candidate(
        patched_confirm, base_confirm,
        min_success_gain=min_success_gain,
        min_err_gain=min_err_gain,
        max_err_regress=max_err_regress,
    )
    init_candidates = [{
        "name": "space_obs",
        "policy": analytic_policy,
        "corr": encoder_correction,
        "search": patched_search,
        "confirm": patched_confirm,
        "accepted": bool(space_accepted),
        "detail": space_accept_detail,
        "edits": list(edits),
    }]
    group_search = None
    group_confirm = None
    group_accepted = False
    group_accept_detail = None
    if len(group_edits) > 0:
        group_search = eval_search(group_policy, encoder_correction)
        group_confirm = eval_confirm(group_policy, encoder_correction)
        group_accepted, group_accept_detail = _accept_candidate(
            group_confirm, base_confirm,
            min_success_gain=min_success_gain,
            min_err_gain=min_err_gain,
            max_err_regress=max_err_regress,
        )
        init_candidates.append({
            "name": "space_obs_group",
            "policy": group_policy,
            "corr": encoder_correction,
            "search": group_search,
            "confirm": group_confirm,
            "accepted": bool(group_accepted),
            "detail": group_accept_detail,
            "edits": list(edits) + list(group_edits),
        })
    accepted_pool = [c for c in init_candidates if c["accepted"]]
    if accepted_pool:
        chosen_init = max(
            accepted_pool,
            key=lambda c: (
                float(c["confirm"]["success_final_0.05"]),
                -float(c["confirm"]["mean_final_err"]),
                _result_score(c["search"]),
            ),
        )
        accepted = True
    else:
        chosen_init = max(init_candidates, key=lambda c: _result_score(c["search"]))
        accepted = False
    analytic_accepted = bool(accepted)
    analytic_accept_detail = chosen_init["detail"]
    current_policy = chosen_init["policy"]
    current_corr = chosen_init["corr"]
    current_search = chosen_init["search"]
    current_confirm = chosen_init["confirm"]
    current_score = _result_score(current_search)
    edits = list(chosen_init["edits"])
    selected_initial_candidate = chosen_init["name"]

    if verbose:
        print(
            f"[online] analytic verify base={base_confirm['success_final_0.05']:.2f} "
            f"err={base_confirm['mean_final_err']:.4f} space_obs={patched_confirm['success_final_0.05']:.2f} "
            f"({space_accepted}) group={None if group_confirm is None else group_confirm['success_final_0.05']} "
            f"({group_accepted}) selected={selected_initial_candidate} accepted={accepted} "
            f"elapsed={time.time()-t0:.1f}s",
            flush=True,
        )

    # ---- 5) unified multi-round candidate search on Genesis ----
    search_history = []
    search_accepted = False
    candidates = list(unified_candidates()) + list(group_candidate_ops)
    for round_idx in range(int(max_search_rounds)):
        # Skip search when the current policy is already essentially perfect.
        if float(current_search["success_final_0.05"]) >= 0.99 and float(current_search["mean_final_err"]) < 0.015:
            break
        round_rows = []
        ranked = []
        for name, ops in candidates:
            cand_policy, cand_edits = apply_candidate_ops(current_policy, ops)
            cand_search = eval_search(cand_policy, current_corr)
            score = _result_score(cand_search)
            ranked.append((score, name, ops, cand_policy, cand_search, cand_edits))
            round_rows.append({
                "name": name,
                "search_success": cand_search["success_final_0.05"],
                "search_mean_err": cand_search["mean_final_err"],
                "score": score,
            })
            if verbose:
                print(
                    f"[online] round{round_idx} {name}: search succ={cand_search['success_final_0.05']:.2f} "
                    f"err={cand_search['mean_final_err']:.4f} score={score:.4f}",
                    flush=True,
                )
        ranked.sort(key=lambda x: -x[0])
        best_score, best_name, best_ops, best_policy, best_search, best_edits = ranked[0]
        improved = best_score > current_score + 1e-6
        round_info = {
            "round": round_idx,
            "current_score": current_score,
            "candidates": round_rows,
            "best_name": best_name,
            "best_score": best_score,
            "search_improved": bool(improved),
            "confirm_trials": [],
        }
        if not improved:
            search_history.append(round_info)
            if verbose:
                print(f"[online] round{round_idx}: no search improvement; stop search", flush=True)
            break
        # Confirm top candidates (up to 2) on the independent confirm split.
        confirm_trials = []
        chosen = None
        for score, name, ops, cand_policy, cand_search, cand_edits in ranked[:2]:
            if score <= current_score + 1e-6:
                continue
            cand_confirm = eval_confirm(cand_policy, current_corr)
            cs = float(cand_confirm["success_final_0.05"])
            ref_confirm = current_confirm if accepted else base_confirm
            ok, accept_detail = _accept_candidate(
                cand_confirm, ref_confirm,
                min_success_gain=min_success_gain,
                min_err_gain=min_err_gain,
                max_err_regress=max_err_regress,
            )
            confirm_trials.append({
                "name": name,
                "ops": ops,
                "confirm_success": cs,
                "confirm_mean_err": cand_confirm["mean_final_err"],
                "ref_confirm_success": float(ref_confirm["success_final_0.05"]),
                "ref_confirm_mean_err": float(ref_confirm["mean_final_err"]),
                "accept_detail": accept_detail,
                "accepted": bool(ok),
            })
            if verbose:
                print(
                    f"[online] round{round_idx} confirm {name}: succ={cs:.2f} "
                    f"err={cand_confirm['mean_final_err']:.4f} accepted={ok}",
                    flush=True,
                )
            if ok:
                chosen = (name, ops, cand_policy, cand_search, cand_confirm, cand_edits)
                break
        round_info["confirm_trials"] = confirm_trials
        search_history.append(round_info)
        if chosen is None:
            break
        name, ops, cand_policy, cand_search, cand_confirm, cand_edits = chosen
        current_policy = cand_policy
        current_confirm = cand_confirm
        current_search = cand_search
        current_score = _result_score(cand_search)
        accepted = True
        search_accepted = True
        edits.extend(cand_edits)
        edits.append(type(cand_edits[0])(
            kind="online_search_accept",
            description=f"accepted unified online candidate: {name}",
            params={"round": round_idx, "candidate": name, "ops": ops},
            stats={"search_score": float(current_score)},
        ))
        if verbose:
            print(f"[online] round{round_idx}: accepted {name} -> confirm_success={current_confirm['success_final_0.05']:.2f}", flush=True)

    final_policy = current_policy if accepted else base_policy
    final_corr = current_corr if accepted else None
    final_confirm = current_confirm if accepted else base_confirm
    final_source = "final" if accepted else "base_rejected"
    holdout_validation = {"enabled": False}
    if use_holdout_validation and accepted:
        base_holdout = eval_holdout(base_policy, None)
        final_holdout = eval_holdout(current_policy, current_corr)
        ok_final, detail_final = _accept_candidate(
            final_holdout, base_holdout,
            min_success_gain=min_success_gain,
            min_err_gain=min_err_gain,
            max_err_regress=max_err_regress,
        )
        holdout_validation = {
            "enabled": True,
            "seeds": list(holdout_seeds),
            "episodes": int(holdout_episodes),
            "base": _compact_result(base_holdout),
            "final": _compact_result(final_holdout),
            "final_ok": bool(ok_final),
            "final_accept_detail": detail_final,
            "final_source": "final",
        }
        if not ok_final:
            fallback_policy = base_policy
            fallback_corr = None
            fallback_confirm = base_confirm
            fallback_edits = edits
            fallback_accepted = False
            fallback_source = "base_fallback"
            if search_accepted:
                init_policy = chosen_init["policy"]
                init_corr = chosen_init["corr"]
                init_holdout = eval_holdout(init_policy, init_corr)
                ok_init, detail_init = _accept_candidate(
                    init_holdout, base_holdout,
                    min_success_gain=min_success_gain,
                    min_err_gain=min_err_gain,
                    max_err_regress=max_err_regress,
                )
                holdout_validation.update({
                    "initial": _compact_result(init_holdout),
                    "initial_ok": bool(ok_init),
                    "initial_accept_detail": detail_init,
                })
                if ok_init:
                    fallback_policy = init_policy
                    fallback_corr = init_corr
                    fallback_confirm = chosen_init["confirm"]
                    fallback_edits = list(chosen_init["edits"])
                    fallback_accepted = True
                    fallback_source = "initial_fallback"
            final_policy = fallback_policy
            final_corr = fallback_corr
            final_confirm = fallback_confirm
            accepted = bool(fallback_accepted)
            edits = fallback_edits
            final_source = fallback_source
            holdout_validation["final_source"] = fallback_source
        if verbose:
            print(
                f"[online] holdout base={base_holdout['success_final_0.05']:.2f} "
                f"final={final_holdout['success_final_0.05']:.2f} ok={ok_final} "
                f"source={final_source}",
                flush=True,
            )
    elif not accepted:
        final_source = "base_rejected"
    return {
        "theta_space": theta_space,
        "obs_bias_est": obs_bias_est.tolist(),
        "encoder_offset_correction": encoder_correction.tolist(),
        "accepted": bool(accepted),
        "analytic_accepted": analytic_accepted,
        "analytic_accept_detail": analytic_accept_detail,
        "space_obs_accepted": bool(space_accepted),
        "space_obs_accept_detail": space_accept_detail,
        "group_analytic_accepted": bool(group_accepted),
        "group_analytic_accept_detail": group_accept_detail,
        "selected_initial_candidate": selected_initial_candidate,
        "theta_group_est": group_info.get("theta_group"),
        "group_probe_info": {
            "theta_group": group_info.get("theta_group"),
            "probe_errors": group_info.get("probe_errors"),
            "probe_frames": group_info.get("probe_frames"),
            "probe_sensor_noise": group_info.get("probe_sensor_noise"),
            "adaptive_candidate_names": [n for n, _ in group_candidate_ops],
            "num_edits": 0,
            "edit_kinds": [],
        },
        "acceptance_rule": {
            "min_success_gain": float(min_success_gain),
            "min_err_gain": float(min_err_gain),
            "max_err_regress": float(max_err_regress),
            "confirm_episodes_total": int(len(patched_confirm.get("results") or [])),
        },
        "analytic_verify_base": _compact_result(base_confirm),
        "analytic_verify_patched": _compact_result(patched_confirm),
        "verify_base": _compact_result(base_confirm),
        "verify_patched": _compact_result(final_confirm),
        "holdout_validation": holdout_validation,
        "final_source": final_source,
        "search_history": search_history,
        "edits": [e.to_dict() if hasattr(e, "to_dict") else e for e in edits],
        "policy": final_policy,
        "encoder_correction": final_corr,
        "ablation_variants": {
            "obs_bias_only": {"policy": obs_only_policy, "encoder_correction": None},
            "space_only": {"policy": space_policy, "encoder_correction": encoder_correction},
            "analytic": {"policy": analytic_policy, "encoder_correction": encoder_correction},
            **({"group_analytic": {"policy": group_policy, "encoder_correction": encoder_correction}}
               if len(group_edits) > 0 else {}),
        },
        "policy_changed_by_search": bool(search_accepted and final_source == "final"),
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="robot_assets")
    ap.add_argument("--robot", default="xarm7")
    ap.add_argument("--force-robot", default=None,
                    help="override scenario robot_id/policy for cross-robot matrix (e.g. kuka_iiwa_14)")
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--search-seeds", default="1000,1001,1002")
    ap.add_argument("--confirm-seeds", default="2000,2001,2002")
    ap.add_argument("--search-episodes", type=int, default=8)
    ap.add_argument("--confirm-episodes", type=int, default=20)
    ap.add_argument("--max-search-rounds", type=int, default=2)
    ap.add_argument("--min-success-gain", type=float, default=0.05)
    ap.add_argument("--min-err-gain", type=float, default=0.02)
    ap.add_argument("--max-err-regress", type=float, default=0.01)
    ap.add_argument("--holdout-seeds", default="3000,3001,3002,3003,3004,3005")
    ap.add_argument("--holdout-episodes", type=int, default=10)
    ap.add_argument("--holdout-validation", action="store_true",
                    help="enable independent holdout validation with fallback")
    ap.add_argument("--eval-ablations", action="store_true")
    ap.add_argument("--group-calibration", action="store_true",
                    help="enable active Genesis group probing + analytic group patch")
    ap.add_argument("--probe-sim-dt", type=float, default=0.001)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    scenario = resolve_scenario(args.suite, args.robot, args.scenario)
    if args.force_robot:
        override = args.force_robot
        paths = robot_base_policy_paths()
        if override not in paths:
            raise KeyError(f"no base policy mapping for robot {override}")
        scenario.robot_id = override
        scenario.policy_path = paths[override]
    robot = getattr(scenario, "robot_id", None) or args.robot
    profile = get_profile(robot)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    search_seeds = [int(x) for x in args.search_seeds.split(",") if x.strip()]
    confirm_seeds = [int(x) for x in args.confirm_seeds.split(",") if x.strip()]
    holdout_seeds = [int(x) for x in args.holdout_seeds.split(",") if x.strip()]

    t0 = time.time()
    group_shift = getattr(scenario, "group_shift", None)
    object_spec = getattr(scenario, "object_spec", None)
    env = GenesisPickCubeEnv(
        robot_profile=robot,
        xml_path=profile.xml_path,
        space_shift=getattr(scenario, "space_shift", None),
        group_shift=group_shift,
        object_spec=object_spec,
    )
    # Fine-timestep probe scene (uniform 0.001s for every profile): the active
    # system-ID probe needs stable high-stiffness servo response; policy
    # evaluation still uses the standard cross-engine evaluation scene.
    probe_env = GenesisPickCubeEnv(
        robot_profile=robot,
        xml_path=profile.xml_path,
        space_shift=getattr(scenario, "space_shift", None),
        group_shift=group_shift,
        object_spec=object_spec,
        sim_dt=float(args.probe_sim_dt),
    )
    sensor = SensorView(env, scenario, profile)
    print(f"[online] envs built in {time.time()-t0:.1f}s robot={robot} scenario={scenario.name}", flush=True)

    base_path, _, _ = _policy_paths(scenario, args.suite)
    base_policy = load_policy(base_path)
    adapt = online_calibrate(
        env, sensor, scenario, profile,
        probe_env=probe_env,
        object_half_height=float(getattr(object_spec, "half_height", 0.03)),
        search_seeds=search_seeds,
        confirm_seeds=confirm_seeds,
        search_episodes=args.search_episodes,
        confirm_episodes=args.confirm_episodes,
        holdout_seeds=holdout_seeds,
        holdout_episodes=args.holdout_episodes,
        use_holdout_validation=bool(args.holdout_validation),
        max_search_rounds=args.max_search_rounds,
        min_success_gain=args.min_success_gain,
        min_err_gain=args.min_err_gain,
        max_err_regress=args.max_err_regress,
        use_group_calibration=bool(args.group_calibration),
    )

    out = {
        "engine": "genesis_cpu",
        "sim_dt": 0.002,
        "probe_sim_dt": float(args.probe_sim_dt),
        "mode": "genesis_online_adaptation_multiround",
        "suite": args.suite,
        "scenario": scenario.name,
        "robot": robot,
        "force_robot": args.force_robot,
        "episodes": args.episodes,
        "seeds": seeds,
        "search_seeds": search_seeds,
        "confirm_seeds": confirm_seeds,
        "search_episodes": args.search_episodes,
        "confirm_episodes": args.confirm_episodes,
        "confirm_episodes_total": args.confirm_episodes * len(confirm_seeds),
        "holdout_seeds": holdout_seeds,
        "holdout_episodes": args.holdout_episodes,
        "holdout_validation": bool(args.holdout_validation),
        "max_search_rounds": args.max_search_rounds,
        "acceptance_rule": {
            "min_success_gain": args.min_success_gain,
            "min_err_gain": args.min_err_gain,
            "max_err_regress": args.max_err_regress,
        },
        "eval_ablations": bool(args.eval_ablations),
        "group_calibration": bool(args.group_calibration),
        "max_steps": args.max_steps,
        "base_policy": base_path,
        "space_shift": scenario.space_shift.to_dict() if hasattr(scenario.space_shift, "to_dict") else str(scenario.space_shift),
        "obs_bias": list(getattr(scenario, "obs_bias", (0.0, 0.0, 0.0))),
        "obs_noise_std": float(getattr(scenario, "obs_noise_std", 0.0)),
        "online_calibration": {k: adapt[k] for k in (
            "theta_space", "obs_bias_est", "encoder_offset_correction",
            "accepted", "analytic_accepted", "analytic_accept_detail", "acceptance_rule",
            "space_obs_accepted", "space_obs_accept_detail",
            "group_analytic_accepted", "group_analytic_accept_detail",
            "selected_initial_candidate", "theta_group_est", "group_probe_info",
            "analytic_verify_base", "analytic_verify_patched",
            "verify_base", "verify_patched", "holdout_validation", "final_source",
            "search_history", "edits", "elapsed_sec",
        )},
        "policies": {},
    }
    tp0 = time.time()
    base_res = evaluate_policy_genesis(
        env, base_policy, scenario, profile, seeds, args.episodes, args.max_steps,
        encoder_offset_correction=None,
    )
    out["policies"]["base"] = base_res
    print(
        f"[online] base  success={base_res['success_final_0.05']:.3f} "
        f"mean_err={base_res['mean_final_err']:.4f} elapsed={time.time()-tp0:.1f}s",
        flush=True,
    )
    tp1 = time.time()
    adapted_res = evaluate_policy_genesis(
        env, adapt["policy"], scenario, profile, seeds, args.episodes, args.max_steps,
        encoder_offset_correction=adapt["encoder_correction"],
    )
    adapted_res["policy_source"] = "genesis_online_adapted" if adapt["accepted"] else "base_rejected"
    out["policies"]["online_adapted"] = adapted_res
    if args.eval_ablations:
        for abl_name, abl in adapt["ablation_variants"].items():
            ta = time.time()
            abl_res = evaluate_policy_genesis(
                env, abl["policy"], scenario, profile, seeds, args.episodes, args.max_steps,
                encoder_offset_correction=abl.get("encoder_correction"),
            )
            out["policies"][abl_name] = abl_res
            print(
                f"[online] ablation {abl_name} success={abl_res['success_final_0.05']:.3f} "
                f"mean_err={abl_res['mean_final_err']:.4f} elapsed={time.time()-ta:.1f}s",
                flush=True,
            )
    # Persist the final adapted (or fallback base) policy for replay/audit.
    try:
        pdir = ROOT / "logs" / "cross_engine_online_policies" / args.suite
        pdir.mkdir(parents=True, exist_ok=True)
        policy_stem = f"{robot}__{scenario.name}" if getattr(args, "force_robot", None) else scenario.name
        policy_save_path = pdir / f"{policy_stem}.pt"
        save_policy(adapt["policy"], policy_save_path, extra={
            "suite": args.suite,
            "scenario": scenario.name,
            "robot": robot,
            "accepted": bool(adapt["accepted"]),
            "encoder_offset_correction": adapt.get("encoder_correction"),
            "source_script": "cross_engine_genesis_online.py",
        })
        out["adapted_policy_path"] = str(policy_save_path)
    except Exception as exc:
        out["adapted_policy_save_error"] = f"{type(exc).__name__}: {exc}"
    print(
        f"[online] adapted success={adapted_res['success_final_0.05']:.3f} "
        f"mean_err={adapted_res['mean_final_err']:.4f} elapsed={time.time()-tp1:.1f}s",
        flush=True,
    )
    out["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = Path(args.out) if args.out else (
        ROOT / "logs" / f"cross_engine_genesis_online_{args.suite}_{robot}.json"
    )
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=str))
    print(f"[online] saved {out_path}")


if __name__ == "__main__":
    main()
