#!/usr/bin/env python
"""Evaluate a PPO checkpoint directly inside MuJoCo Playground (MJX/warp).

Used to compare against the native MuJoCo replica on the same task:
gives the nominal sim2sim gap for the deterministic exported policy.

Usage:
  python src/eval_playground.py --checkpoint logs/base_policy_20m/<run>/checkpoints/<step> \
      --episodes 100 --seed 0 --out logs/eval_playground_base_20m.json
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
warnings.filterwarnings("ignore")

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

from mujoco_playground import registry


def resolve_checkpoint(path: str) -> Path:
    p = Path(path).resolve()
    dirs = [d for d in p.iterdir() if d.is_dir() and d.name.isdigit()] if p.is_dir() else []
    if dirs:
        p = sorted(dirs, key=lambda d: int(d.name))[-1]
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    ckpt = resolve_checkpoint(args.checkpoint)
    tree = ocp.PyTreeCheckpointer().restore(str(ckpt))
    normalizer, policy_params = tree[0], tree[1]["params"]
    mean = jnp.asarray(np.asarray(normalizer["mean"], dtype=np.float32))
    std = jnp.asarray(np.asarray(normalizer["std"], dtype=np.float32))
    layers = [
        (jnp.asarray(policy_params[f"hidden_{i}"]["kernel"]), jnp.asarray(policy_params[f"hidden_{i}"]["bias"]))
        for i in range(5)
    ]

    def act_single(obs):
        x = (obs - mean) / std
        for i, (k, b) in enumerate(layers):
            x = x @ k + b
            if i < len(layers) - 1:
                x = jax.nn.silu(x)
        return jnp.tanh(x[:8])

    env = registry.load("PandaPickCube", config_overrides={"impl": "warp"})
    keys = jax.random.split(jax.random.PRNGKey(args.seed), args.episodes)
    reset_batch = jax.jit(jax.vmap(env.reset))
    step_batch = jax.jit(jax.vmap(env.step))
    act_batch = jax.jit(jax.vmap(act_single))

    state = reset_batch(keys)
    total_reward = jnp.zeros(args.episodes, dtype=jnp.float32)
    for _ in range(150):
        actions = act_batch(state.obs)
        state = step_batch(state, actions)
        total_reward = total_reward + state.reward

    box_pos = np.asarray(state.data.xpos[:, env._obj_body])
    target_pos = np.asarray(state.info["target_pos"])
    pos_err = np.linalg.norm(box_pos - target_pos, axis=-1)
    rewards = np.asarray(total_reward)
    obs_rot = None  # orientation error not needed; task success = position only

    summary = {
        "checkpoint": str(ckpt),
        "engine": "mujoco_playground_mjx_warp",
        "episodes": args.episodes,
        "seed": args.seed,
        "success_rate_final_0.05": float(np.mean(pos_err < 0.05)),
        "success_rate_final_0.025": float(np.mean(pos_err < 0.025)),
        "mean_episode_reward": float(np.mean(rewards)),
        "mean_final_pos_err": float(np.mean(pos_err)),
        "median_final_pos_err": float(np.median(pos_err)),
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
