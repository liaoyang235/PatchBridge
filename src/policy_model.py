"""PyTorch mirror of the MuJoCo Playground PPO policy MLP (state-based).

Architecture matches `brax.training.agents.ppo.networks.make_ppo_networks` with:
  - policy_hidden_layer_sizes = (32, 32, 32, 32)
  - activation = silu
  - distribution_type = tanh_normal (output 16 = 8 loc + 8 raw scale)
  - normalize_observations = True, normalize = (obs - mean) / std (no clip)

Deterministic deployment action: tanh(loc) = tanh(raw_output[:8]).
Layer names (`hidden_0` ... `hidden_4`) and `weight = kernel.T` mirror the Flax
checkpoint so weight patches map one-to-one onto canonical parameter names.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import torch
import torch.nn as nn

OBS_SIZE = 66
ACTION_SIZE = 8
POLICY_OUTPUT_SIZE = 16  # 8 loc + 8 scale (tanh_normal)
DEFAULT_HIDDEN_SIZES: Sequence[int] = (32, 32, 32, 32)

# Observation layout of PandaPickCube (see pick.py `_get_obs`), 66 dims total.
OBS_LAYOUT = [
    {
        "name": "qpos",
        "start": 0,
        "end": 16,
        "desc": "7 arm + 2 finger joints + box pos(3) + box quat wxyz(4)",
    },
    {
        "name": "qvel",
        "start": 16,
        "end": 31,
        "desc": "7 arm + 2 finger joints + box lin vel(3) + ang vel(3)",
    },
    {"name": "gripper_pos", "start": 31, "end": 34, "desc": "gripper site xpos"},
    {
        "name": "gripper_mat_3_9",
        "start": 34,
        "end": 40,
        "desc": "gripper site xmat row-major[3:]",
    },
    {
        "name": "obj_mat_3_9",
        "start": 40,
        "end": 46,
        "desc": "box xmat row-major[3:]",
    },
    {
        "name": "obj_minus_gripper_pos",
        "start": 46,
        "end": 49,
        "desc": "box pos - gripper site pos",
    },
    {
        "name": "target_minus_obj_pos",
        "start": 49,
        "end": 52,
        "desc": "target mocap pos - box pos",
    },
    {
        "name": "target_mat_minus_obj_mat_0_6",
        "start": 52,
        "end": 58,
        "desc": "target_mat.ravel()[:6] - obj_mat.ravel()[:6]",
    },
    {
        "name": "ctrl_minus_qpos_arm_finger1",
        "start": 58,
        "end": 66,
        "desc": "data.ctrl[8] - qpos[arm 7 + finger_joint1]",
    },
]


class PolicyMLP(nn.Module):
    """State-based MLP policy with observation normalization."""

    def __init__(
        self,
        obs_mean: np.ndarray | Sequence[float] = np.zeros(OBS_SIZE),
        obs_std: np.ndarray | Sequence[float] = np.ones(OBS_SIZE),
        hidden_sizes: Sequence[int] = DEFAULT_HIDDEN_SIZES,
        output_size: int = POLICY_OUTPUT_SIZE,
        obs_size: int = OBS_SIZE,
    ):
        super().__init__()
        self.obs_size = int(obs_size)
        self.action_size = ACTION_SIZE
        self.output_size = int(output_size)
        self.hidden_sizes = tuple(int(x) for x in hidden_sizes)

        self.register_buffer(
            "obs_mean",
            torch.as_tensor(obs_mean, dtype=torch.float32).reshape(self.obs_size),
        )
        self.register_buffer(
            "obs_std",
            torch.as_tensor(obs_std, dtype=torch.float32).reshape(self.obs_size),
        )

        sizes = [self.obs_size, *self.hidden_sizes, self.output_size]
        for i in range(len(sizes) - 1):
            self.add_module(
                f"hidden_{i}", nn.Linear(sizes[i], sizes[i + 1])
            )
        self.activation = nn.SiLU()

    def normalize(self, obs: torch.Tensor) -> torch.Tensor:
        return (obs - self.obs_mean) / self.obs_std

    def forward_logits(self, obs: torch.Tensor) -> torch.Tensor:
        """Returns raw MLP output (16 = 8 loc + 8 raw scale)."""
        x = self.normalize(obs)
        n_layers = len(self.hidden_sizes) + 1
        for i in range(n_layers):
            x = getattr(self, f"hidden_{i}")(x)
            if i < n_layers - 1:
                x = self.activation(x)
        return x

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic deployment action: tanh(loc), shape (..., 8)."""
        logits = self.forward_logits(obs)
        return torch.tanh(logits[..., : self.action_size])

    # ----- canonical (Flax-style) weight access helpers -----

    def set_from_flax_params(self, params: Dict[str, Dict[str, np.ndarray]]) -> None:
        """Load `hidden_i/kernel` (in, out) + `bias` (out,) into Linear layers."""
        n_layers = len(self.hidden_sizes) + 1
        for i in range(n_layers):
            layer = getattr(self, f"hidden_{i}")
            p = params[f"hidden_{i}"]
            kernel = np.asarray(p["kernel"], dtype=np.float32)
            bias = np.asarray(p["bias"], dtype=np.float32)
            assert layer.weight.shape == (kernel.shape[1], kernel.shape[0]), (
                f"layer {i} shape mismatch: torch {tuple(layer.weight.shape)} "
                f"vs kernel {kernel.shape}"
            )
            with torch.no_grad():
                layer.weight.copy_(torch.from_numpy(kernel.T.copy()))
                layer.bias.copy_(torch.from_numpy(bias))

    def export_flax_params(self) -> Dict[str, Dict[str, np.ndarray]]:
        """Export back to canonical `hidden_i/kernel` (+bias) dict."""
        out = {}
        for i in range(len(self.hidden_sizes) + 1):
            layer = getattr(self, f"hidden_{i}")
            out[f"hidden_{i}"] = {
                "kernel": layer.weight.detach().T.cpu().numpy().astype(np.float32),
                "bias": layer.bias.detach().cpu().numpy().astype(np.float32),
            }
        return out


def load_policy(path: str | Path) -> PolicyMLP:
    """Load a PolicyMLP saved by src/export_policy.py."""
    path = Path(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, nn.Module):
        return ckpt.eval()
    model = PolicyMLP(
        obs_mean=ckpt["obs_mean"],
        obs_std=ckpt["obs_std"],
        hidden_sizes=ckpt.get("hidden_sizes", DEFAULT_HIDDEN_SIZES),
        output_size=ckpt.get("output_size", POLICY_OUTPUT_SIZE),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def save_policy(
    model: PolicyMLP,
    path: str | Path,
    extra: Dict | None = None,
) -> None:
    payload = {
        "format": "franka_sim2sim_policy_v1",
        "obs_mean": model.obs_mean.detach().cpu().numpy(),
        "obs_std": model.obs_std.detach().cpu().numpy(),
        "hidden_sizes": list(model.hidden_sizes),
        "output_size": model.output_size,
        "state_dict": model.state_dict(),
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)
