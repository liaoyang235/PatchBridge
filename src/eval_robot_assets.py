#!/usr/bin/env python
"""Evaluate zero-shot base PickCube policies across different robot assets.

Runs native MuJoCo sim2sim (realistic observation layer optional) for each
robot profile's task XML and trained policy over fixed episode seeds.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from agent.observation import evaluate_scenario_realistic
from agent.scenarios import build_robot_assets_suite
from perturb import GroupShift, ShiftedEnv, SpaceShift
from policy_model import load_policy
from robot_envs.profiles import get_profile
from shift_baseline import evaluate_scenario, sample_episodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", default="xarm7,kinova_gen3,kuka_iiwa_14,flexiv_rizon4,franka_fr3,unitree_g1")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--mode", default="shifted", choices=["nominal", "shifted"])
    ap.add_argument("--realistic", action="store_true", default=True)
    ap.add_argument("--out", default="logs/robot_assets_base_eval.json")
    args = ap.parse_args()

    suite = {s.robot_id: s for s in build_robot_assets_suite()}
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    results = {}
    for rid in [x.strip() for x in args.robots.split(",") if x.strip()]:
        prof = get_profile(rid)
        scen = suite.get(rid)
        policy_path = (scen.policy_path if scen and scen.policy_path else
                       f"logs/exported_policy/{rid}_base/policy.pt")
        p = Path(policy_path)
        if not p.exists():
            print(f"[skip] {rid}: missing policy {policy_path}")
            continue
        policy = load_policy(p)
        per_seed = []
        for seed in seeds:
            env = ShiftedEnv(robot_profile=prof)
            eps = sample_episodes(env, args.episodes, seed)
            if args.mode == "shifted" and scen is not None:
                space = scen.space_shift
                group = scen.group_shift
                obs_bias = scen.obs_bias
                obs_noise = scen.obs_noise_std
            else:
                space = SpaceShift()
                group = GroupShift()
                obs_bias = (0.0, 0.0, 0.0)
                obs_noise = 0.0
            t0 = time.time()
            if args.realistic:
                summ, _ = evaluate_scenario_realistic(
                    policy, eps, space, group,
                    obs_bias=obs_bias, obs_noise_std=obs_noise,
                    seed=seed, robot_profile=prof,
                )
            else:
                summ, _ = evaluate_scenario(policy, eps, space, group,
                                            robot_profile=prof)
            per_seed.append({
                "seed": seed,
                "success_final_0.05": summ["success_final_0.05"],
                "success_final_0.025": summ["success_final_0.025"],
                "mean_reward": summ["mean_reward"],
                "mean_final_pos_err": summ["mean_final_pos_err"],
                "elapsed_sec": round(time.time() - t0, 2),
            })
        succ = [r["success_final_0.05"] for r in per_seed]
        row = {
            "robot_id": rid,
            "policy": policy_path,
            "mode": args.mode,
            "episodes": args.episodes,
            "seeds": seeds,
            "mean_success": float(np.mean(succ)),
            "std_success": float(np.std(succ)),
            "per_seed": per_seed,
        }
        results[rid] = row
        print(f"{rid:<16} success={row['mean_success']:.3f}±{row['std_success']:.3f} "
              f"per_seed={[round(x, 3) for x in succ]}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, out.open("w"), indent=2)
    print("saved:", out)


if __name__ == "__main__":
    main()
