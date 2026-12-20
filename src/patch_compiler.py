"""Calibration-to-weight Patch Compiler.

Compiles estimated calibration parameters (theta_space / theta_group) into
zero-gradient edits of the white-box MLP policy weights (`PolicyMLP`).

Analytic edit primitives:
  1. Observation bias correction (first layer bias):
     hidden_0.bias -= (hidden_0.weight / obs_std) @ delta_raw
     where delta_raw is an additive bias present in the observed obs vector.
  2. Output logit row gain (last layer rows 0..7 = 7 arm + gripper action locs):
     action_j = tanh(logit_j) -> tanh(gain_j * logit_j)
     (used for kp compensation, mass/gripper squeeze compensation).

Every edit is logged with before/after statistics for auditing / consistency
checks. Edits are performed on a deep copy; the base policy is never mutated.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from policy_model import ACTION_SIZE, OBS_SIZE, PolicyMLP

OBS_QPOS_ARM = slice(0, 7)
OBS_TARGET_MINUS_OBJ = slice(49, 52)
OBS_CTRL_MINUS_QPOS = slice(58, 65)


@dataclass
class PatchEdit:
    kind: str
    description: str
    params: Dict[str, Any] = field(default_factory=dict)
    stats: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def make_obs_bias_delta(
    zero_offset: Optional[np.ndarray] = None,
    target_obs_offset: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build additive observation bias vector in raw obs units (66,)."""
    delta = np.zeros(OBS_SIZE, dtype=np.float64)
    if zero_offset is not None:
        b = np.asarray(zero_offset, dtype=np.float64).reshape(7)
        # Observed qpos block has q_true + b; observed (ctrl - qpos) block
        # has (ctrl - q_true) - b.
        delta[OBS_QPOS_ARM] += b
        delta[OBS_CTRL_MINUS_QPOS] -= b
    if target_obs_offset is not None:
        delta[OBS_TARGET_MINUS_OBJ] += np.asarray(target_obs_offset, dtype=np.float64).reshape(3)
    return delta


def apply_obs_bias_correction(
    model: PolicyMLP,
    delta_raw: np.ndarray,
    label: str = "obs_bias_correction",
) -> PatchEdit:
    """Compensate an additive raw-obs bias by editing hidden_0.bias in place."""
    delta = np.asarray(delta_raw, dtype=np.float64).reshape(OBS_SIZE)
    with torch.no_grad():
        W = model.hidden_0.weight.detach().cpu().numpy().astype(np.float64)  # (32, 66)
        std = model.obs_std.detach().cpu().numpy().astype(np.float64)
        bias_before = model.hidden_0.bias.detach().cpu().numpy().copy()
        correction = (W / std[None, :]) @ delta
        model.hidden_0.bias.sub_(torch.from_numpy(correction.astype(np.float32)))
        bias_after = model.hidden_0.bias.detach().cpu().numpy().copy()
    return PatchEdit(
        kind=label,
        description="first-layer bias shift cancelling additive observation bias",
        params={"delta_raw_nonzero": np.nonzero(delta)[0].tolist(),
                "delta_max_abs": float(np.max(np.abs(delta)))},
        stats={"bias_change_l2": float(np.linalg.norm(bias_after - bias_before)),
               "bias_change_max": float(np.max(np.abs(bias_after - bias_before)))},
    )


def apply_output_row_gain(
    model: PolicyMLP,
    action_index: int,
    gain: float,
    label: str = "output_row_gain",
    description: str = "",
) -> PatchEdit:
    """Scale last-layer logit row for one action dim (tanh(gain * logit))."""
    assert 0 <= action_index < ACTION_SIZE
    gain = float(gain)
    if gain <= 0:
        raise ValueError(f"gain must be positive, got {gain}")
    with torch.no_grad():
        w_before = model.hidden_4.weight[action_index].detach().cpu().numpy().copy()
        b_before = float(model.hidden_4.bias[action_index].detach().cpu().numpy())
        model.hidden_4.weight[action_index] *= gain
        model.hidden_4.bias[action_index] *= gain
        w_after = model.hidden_4.weight[action_index].detach().cpu().numpy().copy()
    return PatchEdit(
        kind=label,
        description=description or f"scale output logit row {action_index} by {gain:.3f}",
        params={"action_index": int(action_index), "gain": gain},
        stats={
            "weight_l2_before": float(np.linalg.norm(w_before)),
            "weight_l2_after": float(np.linalg.norm(w_after)),
            "bias_before": b_before,
            "bias_after": float(model.hidden_4.bias[action_index].detach().cpu().numpy()),
        },
    )


def compile_space_patch(
    base_policy: PolicyMLP,
    theta_space: Dict[str, Any],
    kp_gain_clip: tuple = (0.5, 3.0),
) -> tuple[PolicyMLP, List[PatchEdit]]:
    """Compile estimated theta_space into a patched policy copy."""
    patched = copy.deepcopy(base_policy)
    edits: List[PatchEdit] = []

    zero_off = np.asarray(theta_space.get("zero_offset", np.zeros(7)), dtype=np.float64)
    if np.any(np.abs(zero_off) > 0.004):
        target_off = np.asarray(theta_space.get("target_obs_offset", np.zeros(3)), dtype=np.float64)
        delta = make_obs_bias_delta(zero_offset=zero_off, target_obs_offset=target_off)
        edits.append(apply_obs_bias_correction(patched, delta, label="space_zero_offset"))

    kp_scale = np.asarray(theta_space.get("kp_scale", np.ones(7)), dtype=np.float64)
    for j in range(7):
        # estimator has a ~5-10% systematic scale bias; ignore near-nominal
        kp_j = float(np.clip(kp_scale[j], 1e-3, 1e3))
        if abs(kp_j - 1.0) > 0.15:
            gain = (1.0 / kp_j) ** 0.75
            gain = float(np.clip(gain, kp_gain_clip[0], kp_gain_clip[1]))
            edits.append(
                apply_output_row_gain(
                    patched,
                    j,
                    gain,
                    label="space_kp_compensation",
                    description=f"joint {j + 1}: kp_scale={kp_j:.3f} -> logit gain {gain:.3f}",
                )
            )

    delay = int(theta_space.get("action_delay_steps", 0))
    if delay > 0:
        # Static weight edits cannot implement temporal phase lead; record that
        # the analytic compiler cannot fix this and fall back to rollout-based
        # repair / ask for LLM fallback in deployment.
        edits.append(
            PatchEdit(
                kind="space_delay_uncompensated",
                description=f"action delay {delay} steps is not analytically compensable by static weight edits",
                params={"action_delay_steps": delay},
                stats={},
            )
        )
    return patched, edits


def apply_hidden_layer_gain(
    model: PolicyMLP,
    layer_index: int,
    gain: float,
    label: str = "hidden_layer_gain",
    description: str = "",
) -> PatchEdit:
    """Scale all weights/biases of an internal hidden layer (obs-dependent mapping edit)."""
    idx = int(layer_index)
    if idx not in (1, 2, 3):
        raise ValueError(f"hidden_layer_gain layer_index must be 1, 2, or 3, got {idx}")
    gain = float(gain)
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError(f"gain must be positive, got {gain}")
    layer = getattr(model, f"hidden_{idx}")
    with torch.no_grad():
        w_before = layer.weight.detach().cpu().numpy().copy()
        b_before = layer.bias.detach().cpu().numpy().copy()
        layer.weight.mul_(gain)
        layer.bias.mul_(gain)
        w_after = layer.weight.detach().cpu().numpy().copy()
        b_after = layer.bias.detach().cpu().numpy().copy()
    return PatchEdit(
        kind=label,
        description=description or f"scale hidden layer {idx} weights and bias by {gain:.3f}",
        params={"layer_index": idx, "gain": gain},
        stats={
            "weight_l2_before": float(np.linalg.norm(w_before)),
            "weight_l2_after": float(np.linalg.norm(w_after)),
            "bias_change_l2": float(np.linalg.norm(b_after - b_before)),
        },
    )


def apply_output_bias_shift(
    model: PolicyMLP,
    action_index: int,
    bias_delta: float,
    label: str = "output_bias_shift",
    description: str = "",
) -> PatchEdit:
    """Add a constant bias to one logit row (tanh(logit + delta))."""
    assert 0 <= action_index < ACTION_SIZE
    with torch.no_grad():
        b_before = float(model.hidden_4.bias[action_index].detach().cpu().numpy())
        model.hidden_4.bias[action_index] += float(bias_delta)
        b_after = float(model.hidden_4.bias[action_index].detach().cpu().numpy())
    return PatchEdit(
        kind=label,
        description=description or f"shift output logit row {action_index} bias by {bias_delta:+.3f}",
        params={"action_index": int(action_index), "bias_delta": float(bias_delta)},
        stats={"bias_before": b_before, "bias_after": b_after},
    )


def compile_group_patch(
    base_policy: PolicyMLP,
    theta_group: Dict[str, Any],
    nominal: Optional[Dict[str, float]] = None,
) -> tuple[PolicyMLP, List[PatchEdit]]:
    """Compile estimated theta_group features into a patched policy copy."""
    if nominal is None:
        nominal = {
            "mass_kg": 0.0993,
            "friction_ratio": 0.916,
            "stiffness_N_per_m": 6825.0,
            "slip_ratio": 0.056,
        }
    patched = copy.deepcopy(base_policy)
    edits: List[PatchEdit] = []

    mass = theta_group.get("mass_kg")
    mass_ratio = 1.0
    if mass is not None and nominal.get("mass_kg", 0) > 0:
        mass_ratio = float(mass) / float(nominal["mass_kg"])
    friction = theta_group.get("friction_ratio")
    friction_rel = 1.0
    if friction is not None and nominal.get("friction_ratio", 0) > 0:
        friction_rel = float(friction) / float(nominal["friction_ratio"])
    stiffness = theta_group.get("stiffness_N_per_m")
    stiff_rel = 1.0
    if stiffness is not None and nominal.get("stiffness_N_per_m", 0) > 0:
        stiff_rel = float(stiffness) / float(nominal["stiffness_N_per_m"])
    slip = theta_group.get("slip_ratio")
    slip = float(slip) if slip is not None else 0.0

    # ---- heuristics (analytic calibration-to-edit mapping) ----
    grip_gain = 1.0
    grip_bias = 0.0
    arm_gain = 1.0
    is_compliant = stiffness is not None and stiff_rel < 0.4
    if is_compliant:
        # soft / compliant contact: slightly more closed gripper bias
        c_factor = float(np.clip((0.4 - stiff_rel) / 0.4, 0.0, 1.0))
        grip_bias += -0.30 * c_factor
    else:
        # low friction / slippery: amplify arm motion and pre-close gripper
        if friction is not None and friction_rel < 0.75:
            f_factor = float(np.clip((0.75 - friction_rel) / 0.5, 0.0, 1.0))
            arm_gain += 0.40 * f_factor
            grip_bias += -0.20 * f_factor
        # heavy object: stronger squeeze gain and slightly more closing bias
        if mass_ratio > 2.5:
            grip_gain += 0.125 * min(mass_ratio - 1.0, 4.0)
            grip_bias += 0.15
        if slip > 0.45:
            grip_gain += 0.25 * min((slip - 0.45) / 0.55, 1.0)

    arm_gain = float(np.clip(arm_gain, 1.0, 1.5))
    grip_gain = float(np.clip(grip_gain, 1.0, 2.5))
    grip_bias = float(np.clip(grip_bias, -0.3, 0.2))

    if arm_gain > 1.02:
        for j in range(7):
            edits.append(
                apply_output_row_gain(
                    patched,
                    j,
                    arm_gain,
                    label="group_arm_gain",
                    description=f"mass_ratio={mass_ratio:.2f}, fric_rel={friction_rel:.2f} -> arm logit gain {arm_gain:.2f}",
                )
            )
    if grip_gain > 1.02:
        edits.append(
            apply_output_row_gain(
                patched,
                7,
                grip_gain,
                label="group_grip_squeeze",
                description=f"mass_ratio={mass_ratio:.2f}, slip={slip:.2f}, stiff_rel={stiff_rel:.2f} -> gripper logit gain {grip_gain:.2f}",
            )
        )
    if abs(grip_bias) > 0.01:
        edits.append(
            apply_output_bias_shift(
                patched,
                7,
                grip_bias,
                label="group_grip_bias",
                description=f"fric_rel={friction_rel:.2f}, stiff_rel={stiff_rel:.2f} -> gripper logit bias {grip_bias:+.2f}",
            )
        )
    return patched, edits


def run_consistency_check(base_policy: PolicyMLP, patched_policy: PolicyMLP, theta_space: Dict[str, Any]) -> Dict[str, Any]:
    """Verify that zero-offset obs-bias patch makes patched(obs+delta)==base(obs)."""
    zero_off = np.asarray(theta_space.get("zero_offset", np.zeros(7)), dtype=np.float64)
    if not np.any(np.abs(zero_off) > 0.004):
        return {"checked": False}
    delta = make_obs_bias_delta(zero_offset=zero_off)
    rng = np.random.default_rng(0)
    # realistic normalized-ish obs with bias delta added
    obs = rng.normal(0, 2, size=(32, OBS_SIZE)).astype(np.float32)
    obs_biased = obs + delta.astype(np.float32)[None, :]
    with torch.no_grad():
        a_base = base_policy(torch.from_numpy(obs)).numpy()
        a_patch = patched_policy(torch.from_numpy(obs_biased)).numpy()
    diff = float(np.max(np.abs(a_base - a_patch)))
    return {"checked": True, "max_abs_action_diff": diff, "passed": bool(diff < 1e-4)}
