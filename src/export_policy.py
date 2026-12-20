#!/usr/bin/env python
"""Export a MuJoCo Playground / Brax PPO checkpoint to deployment artifacts.

Usage:
  python src/export_policy.py \
      --checkpoint logs/base_policy_20m/<run>/checkpoints/<step> \
      --output logs/exported_policy/<name>

Outputs:
  policy.pt        torch state_dict + obs mean/std (see src/policy_model.py)
  policy.onnx      raw obs (B,66) -> deterministic action (B,8)
  policy_spec.json obs layout, normalization, action/control spec, provenance

The exporter validates the PyTorch mirror against the JAX reference formula
computed directly from the restored checkpoint leaves, and the ONNX graph
against PyTorch via onnxruntime.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")

import orbax.checkpoint as ocp

from policy_model import (
    ACTION_SIZE,
    OBS_LAYOUT,
    OBS_SIZE,
    POLICY_OUTPUT_SIZE,
    PolicyMLP,
    save_policy,
)


def resolve_checkpoint(path: str) -> Path:
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(p)
    # If given a checkpoints/ dir or run dir, pick the latest numeric step.
    candidates = []
    if p.is_dir():
        subdirs = [d for d in p.iterdir() if d.is_dir() and d.name.isdigit()]
        if subdirs:
            candidates = subdirs
        elif (p / "checkpoints").is_dir():
            ck = p / "checkpoints"
            candidates = [d for d in ck.iterdir() if d.is_dir() and d.name.isdigit()]
    if candidates:
        p = sorted(candidates, key=lambda d: int(d.name))[-1]
    if not (p / "commit_success.txt").exists():
        print(f"[warn] {p} has no commit_success.txt; checkpoint may be incomplete")
    return p


def restore_params(ckpt_dir: Path):
    tree = ocp.PyTreeCheckpointer().restore(str(ckpt_dir))
    # Saved by brax PPO: [normalizer, policy_params, value_params]
    assert len(tree) == 3, f"unexpected checkpoint tree length: {len(tree)}"
    normalizer = tree[0]
    policy_params = tree[1]["params"]
    mean = np.asarray(normalizer["mean"], dtype=np.float32)
    std = np.asarray(normalizer["std"], dtype=np.float32)
    return mean, std, policy_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="checkpoint step dir / checkpoints dir / run dir")
    ap.add_argument("--output", required=True, help="output directory")
    ap.add_argument("--no_onnx", action="store_true")
    ap.add_argument("--mount", default=None, help="optional robot mount name metadata")
    args = ap.parse_args()

    ckpt_dir = resolve_checkpoint(args.checkpoint)
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"checkpoint: {ckpt_dir}")
    print(f"output:     {out_dir}")

    mean, std, policy_params = restore_params(ckpt_dir)
    assert mean.shape == (OBS_SIZE,) and std.shape == (OBS_SIZE,), (mean.shape, std.shape)
    print(f"obs mean range [{mean.min():.4f}, {mean.max():.4f}], std range [{std.min():.4f}, {std.max():.4f}]")
    keys = sorted(policy_params.keys(), key=lambda k: int(k.split("_")[-1]))
    print("policy layers:", {k: (tuple(policy_params[k]["kernel"].shape), tuple(policy_params[k]["bias"].shape)) for k in keys})

    model = PolicyMLP(obs_mean=mean, obs_std=std)
    model.set_from_flax_params(policy_params)
    model.eval()

    # ---- validate torch mirror against a JAX reference on random obs ----
    import jax
    import jax.numpy as jnp

    jax_mean = jnp.asarray(mean)
    jax_std = jnp.asarray(std)
    jax_layers = [
        (jnp.asarray(policy_params[f"hidden_{i}"]["kernel"]), jnp.asarray(policy_params[f"hidden_{i}"]["bias"]))
        for i in range(len(model.hidden_sizes) + 1)
    ]

    @jax.jit
    def jax_action(obs):
        x = (obs - jax_mean) / jax_std
        for i, (k, b) in enumerate(jax_layers):
            x = x @ k + b
            if i < len(jax_layers) - 1:
                x = jax.nn.silu(x)
        return jnp.tanh(x[:, :ACTION_SIZE])

    rng = np.random.default_rng(0)
    test_obs = rng.normal(0.0, 3.0, size=(64, OBS_SIZE)).astype(np.float32)
    test_obs[0] = 0.0
    jax_act = np.asarray(jax_action(jnp.asarray(test_obs)))
    with torch.no_grad():
        torch_act = model(torch.from_numpy(test_obs)).numpy()
    diff = np.max(np.abs(jax_act - torch_act))
    print(f"[check] torch vs jax deterministic action max abs diff: {diff:.3e}")
    assert diff < 1e-4, f"torch/jax mismatch: {diff}"

    # ---- save torch policy ----
    spec = {
        "format": "franka_sim2sim_policy_spec_v1",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source_checkpoint": str(ckpt_dir),
        "robot_mount": args.mount,
        "policy_file": "policy.pt",
        "onnx_file": None if args.no_onnx else "policy.onnx",
        "obs_size": OBS_SIZE,
        "action_size": ACTION_SIZE,
        "policy_hidden_layer_sizes": list(model.hidden_sizes),
        "policy_output_size": POLICY_OUTPUT_SIZE,
        "activation": "silu",
        "distribution_type": "tanh_normal",
        "deterministic_action": "tanh(logits[:8])",
        "obs_normalization": {
            "type": "running_statistics",
            "formula": "(obs - mean) / std",
            "clip": None,
            "note": "std includes std_eps; mean/std are stored in policy.pt (obs_mean, obs_std)",
            "mean": [float(x) for x in mean],
            "std": [float(x) for x in std],
        },
        "obs_layout": OBS_LAYOUT,
        "action_spec": {
            "semantics": "delta joint position target: ctrl = clip(ctrl + action * action_scale, ctrlrange)",
            "action_scale": 0.04,
            "dimensions": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7", "gripper (finger_joint1, 0..0.04)"],
            "range": [[-1.0, 1.0]] * ACTION_SIZE,  # post-tanh
            "ctrlrange": [[-2.8973, 2.8973], [-1.7628, 1.7628], [-2.8973, 2.8973], [-3.0718, -0.0698], [-2.8973, 2.8973], [-0.0175, 3.7525], [-2.8973, 2.8973], [0.0, 0.04]],
            "ctrl_dt": 0.02,
            "sim_dt": 0.005,
            "n_substeps": 4,
            "control_hz": 50.0,
            "episode_length": 150,
            "init_ctrl_source": "keyframe 'home' ctrl (8,)",
            "env_name": "PandaPickCube",
            "xml": "mujoco_playground/_src/manipulation/franka_emika_panda/xmls/mjx_single_cube.xml",
        },
        "weight_mapping": {
            "note": "torch Linear weight (out,in) = flax kernel.T; layer names hidden_i match checkpoint",
            "state_dict_keys": [k for k in model.state_dict().keys()],
        },
    }
    save_policy(model, out_dir / "policy.pt")
    print(f"[saved] {out_dir / 'policy.pt'}")

    # ---- export onnx (raw obs -> deterministic action) ----
    if not args.no_onnx:
        dummy = torch.zeros(1, OBS_SIZE, dtype=torch.float32)
        onnx_path = out_dir / "policy.onnx"
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            input_names=["obs"],
            output_names=["action"],
            dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_act = sess.run(["action"], {"obs": test_obs})[0]
        odiff = np.max(np.abs(ort_act - torch_act))
        print(f"[check] onnx vs torch deterministic action max abs diff: {odiff:.3e}")
        assert odiff < 1e-4, f"onnx/torch mismatch: {odiff}"
        print(f"[saved] {onnx_path}")

    with open(out_dir / "policy_spec.json", "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)
    print(f"[saved] {out_dir / 'policy_spec.json'}")
    print("EXPORT OK")


if __name__ == "__main__":
    main()
