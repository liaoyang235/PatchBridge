#!/usr/bin/env python
"""Evaluate an exported policy in the native MuJoCo PandaPickCube replica.

Usage:
  python src/sim_eval.py --policy logs/exported_policy/<name>/policy.pt \
      --episodes 50 --seed 0 --out logs/eval_<tag>.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from native_env import (
    EPISODE_LENGTH,
    SUCCESS_THRESHOLD,
    SUCCESS_THRESHOLD_TIGHT,
    NativePandaPickCube,
)
from policy_model import load_policy


def resolve_policy_path(path: str) -> Path:
    p = Path(path)
    if p.is_dir():
        p = p / "policy.pt"
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def run_episode(env: NativePandaPickCube, policy, box_pos, target_pos, max_steps: int, seed: int):
    obs = env.reset(box_pos=box_pos, target_pos=target_pos)
    total_reward = 0.0
    best_pos_err = float("inf")
    ever_success_05 = False
    ever_success_025 = False
    done = False
    final_metrics = {}
    for t in range(max_steps):
        with torch.no_grad():
            action = policy(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
        res = env.step(action)
        obs = res.obs
        total_reward += res.reward
        pos_err = res.metrics["pos_err"]
        best_pos_err = min(best_pos_err, pos_err)
        if pos_err < SUCCESS_THRESHOLD:
            ever_success_05 = True
        if pos_err < SUCCESS_THRESHOLD_TIGHT:
            ever_success_025 = True
        final_metrics = res.metrics
        done = res.done
        if done:
            break
    final_pos_err = float(final_metrics["pos_err"])
    return {
        "seed": seed,
        "steps": t + 1,
        "done": done,
        "episode_reward": total_reward,
        "final_pos_err": final_pos_err,
        "best_pos_err": float(best_pos_err),
        "final_rot_err": float(final_metrics["rot_err"]),
        "success_final_0.05": bool(final_pos_err < SUCCESS_THRESHOLD),
        "success_any_0.05": bool(ever_success_05),
        "success_final_0.025": bool(final_pos_err < SUCCESS_THRESHOLD_TIGHT),
        "success_any_0.025": bool(ever_success_025),
        "box_start": [float(x) for x in box_pos],
        "target_pos": [float(x) for x in target_pos],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="policy.pt or exported policy dir")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=EPISODE_LENGTH)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    policy_path = resolve_policy_path(args.policy)
    policy = load_policy(policy_path)
    env = NativePandaPickCube()

    rng = np.random.default_rng(args.seed)
    episodes = []
    t0 = time.time()
    for ep in range(args.episodes):
        box_pos = env.init_obj_pos + rng.uniform([-0.2, -0.2, 0.0], [0.2, 0.2, 0.0])
        target_pos = env.init_obj_pos + rng.uniform([-0.2, -0.2, 0.2], [0.2, 0.2, 0.4])
        ep_res = run_episode(env, policy, box_pos, target_pos, args.max_steps, seed=args.seed * 100000 + ep)
        episodes.append(ep_res)
        if (ep + 1) % max(1, args.episodes // 10) == 0 or args.episodes <= 10:
            print(
                f"[{ep + 1}/{args.episodes}] reward={ep_res['episode_reward']:.2f} "
                f"pos_err={ep_res['final_pos_err']:.4f} success={ep_res['success_final_0.05']}"
            )
    elapsed = time.time() - t0

    n = len(episodes)
    summary = {
        "policy": str(policy_path.resolve()),
        "episodes": n,
        "seed": args.seed,
        "max_steps": args.max_steps,
        "elapsed_sec": elapsed,
        "success_rate_final_0.05": float(np.mean([e["success_final_0.05"] for e in episodes])),
        "success_rate_final_0.025": float(np.mean([e["success_final_0.025"] for e in episodes])),
        "success_rate_any_0.05": float(np.mean([e["success_any_0.05"] for e in episodes])),
        "success_rate_any_0.025": float(np.mean([e["success_any_0.025"] for e in episodes])),
        "mean_episode_reward": float(np.mean([e["episode_reward"] for e in episodes])),
        "mean_final_pos_err": float(np.mean([e["final_pos_err"] for e in episodes])),
        "median_final_pos_err": float(np.median([e["final_pos_err"] for e in episodes])),
        "mean_best_pos_err": float(np.mean([e["best_pos_err"] for e in episodes])),
    }
    print("=== native MuJoCo eval summary ===")
    for k, v in summary.items():
        if k in ("episodes", "max_steps", "seed"):
            continue
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "episodes": episodes}, f, indent=2)
        print(f"saved: {out}")


if __name__ == "__main__":
    main()
