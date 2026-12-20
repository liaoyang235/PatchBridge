#!/usr/bin/env python
"""Baseline robustness sweep: exported base policy under theta_space / theta_group shifts.

Paired evaluation: every scenario is evaluated on the same set of initial
episodes (box/target sampled with the same seed).

Usage:
  python src/shift_baseline.py --policy logs/exported_policy/base_20m/policy.pt \
      --suite all --episodes 30 --seed 0 --out logs/shift_baseline_base_20m.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from native_env import (
    EPISODE_LENGTH,
    SUCCESS_THRESHOLD,
    SUCCESS_THRESHOLD_TIGHT,
)
from perturb import (
    PRESET_GROUPS,
    GroupShift,
    ShiftedEnv,
    SpaceShift,
    sample_pick_place_initial,
)
from policy_model import load_policy


def get_space_scenarios() -> List[SpaceShift]:
    return [
        SpaceShift(name="nominal"),
        SpaceShift(name="kp_x0.5", actuator_kp_scale=0.5),
        SpaceShift(name="kp_x0.25", actuator_kp_scale=0.25),
        SpaceShift(name="kv_x2.0", actuator_kv_scale=2.0),
        SpaceShift(
            name="zero_offset_0.02",
            zero_offset=(0.02, -0.02, 0.015, -0.015, 0.01, -0.01, 0.01),
        ),
        SpaceShift(
            name="zero_offset_0.05",
            zero_offset=(0.05, -0.05, 0.04, -0.04, 0.03, -0.03, 0.025),
        ),
        SpaceShift(name="delay_1", action_delay_steps=1),
        SpaceShift(name="delay_2", action_delay_steps=2),
        SpaceShift(name="delay_3", action_delay_steps=3),
        SpaceShift(name="obs_noise_0.01", obs_noise_std=0.01),
        SpaceShift(name="obs_noise_0.03", obs_noise_std=0.03),
        SpaceShift(name="target_obs_offset", target_obs_offset=(0.02, -0.02, 0.02)),
    ]


def get_group_scenarios() -> List[GroupShift]:
    return [
        PRESET_GROUPS["nominal"],
        PRESET_GROUPS["light_slippery"],
        PRESET_GROUPS["heavy_rough"],
        PRESET_GROUPS["compliant"],
        GroupShift(name="iso_mass_x4", mass_scale=4.0),
        GroupShift(name="iso_friction_x0.25", friction_scale=0.25),
        GroupShift(name="iso_solref_x3", solref_scale=3.0),
        GroupShift(name="iso_com_offset", com_offset=(0.005, 0.005, 0.005)),
        GroupShift(name="iso_gripper_force_x0.2", gripper_force_scale=0.2),
        GroupShift(name="iso_goal_offset_z0.03", goal_offset=(0.0, 0.0, 0.03)),
    ]


def sample_episodes(env: ShiftedEnv, n: int, seed: int):
    from robot_envs.profiles import sample_episode_for_profile
    rng = np.random.default_rng(seed)
    profile = getattr(env, "robot_profile", None)
    eps = []
    for _ in range(n):
        eps.append(sample_episode_for_profile(rng, env.base.init_obj_pos, profile))
    return eps


def evaluate_scenario(
    policy,
    episodes,
    space: Optional[SpaceShift] = None,
    group: Optional[GroupShift] = None,
    max_steps: int = EPISODE_LENGTH,
    object_spec=None,
    robot_mount=None,
    mount_adaptation=None,
    robot_profile=None,
):
    env = ShiftedEnv(space=space, group=group, seed=(space.seed if space else 0),
                     object_spec=object_spec, robot_mount=robot_mount,
                     mount_adaptation=mount_adaptation, robot_profile=robot_profile)
    res_list = []
    for box_pos, target_pos in episodes:
        obs = env.reset(box_pos=box_pos, target_pos=target_pos)
        total_reward = 0.0
        best_pos_err = float("inf")
        ever_05 = False
        ever_025 = False
        done = False
        final = {}
        steps = 0
        for t in range(max_steps):
            with torch.no_grad():
                action = policy(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
            step = env.step(action)
            obs = step.obs
            total_reward += step.reward
            pos_err = step.metrics["pos_err"]
            best_pos_err = min(best_pos_err, pos_err)
            ever_05 |= pos_err < SUCCESS_THRESHOLD
            ever_025 |= pos_err < SUCCESS_THRESHOLD_TIGHT
            final = step.metrics
            done = step.done
            steps = t + 1
            if done:
                break
        final_pos_err = float(final["pos_err"])
        res_list.append(
            {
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
            }
        )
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--suite", default="all", choices=["all", "space", "group", "quick"])
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--filter", type=str, default=None, help="regex on scenario name")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    policy_path = Path(args.policy)
    if policy_path.is_dir():
        policy_path = policy_path / "policy.pt"
    policy = load_policy(policy_path)

    scenarios = []  # (kind, name, space, group)
    if args.suite in ("all", "space", "quick"):
        space_scenarios = get_space_scenarios()
        if args.suite == "quick":
            keep = {"nominal", "kp_x0.5", "zero_offset_0.05", "delay_2", "obs_noise_0.03", "target_obs_offset"}
            space_scenarios = [s for s in space_scenarios if s.name in keep]
        for s in space_scenarios:
            scenarios.append(("space", s.name, s, GroupShift(name="nominal")))
    if args.suite in ("all", "group", "quick"):
        group_scenarios = get_group_scenarios()
        if args.suite == "quick":
            keep = {"nominal", "light_slippery", "heavy_rough", "compliant"}
            group_scenarios = [g for g in group_scenarios if g.name in keep]
        for g in group_scenarios:
            scenarios.append(("group", g.name, SpaceShift(name="space_nominal"), g))

    if args.filter:
        rx = re.compile(args.filter)
        scenarios = [sc for sc in scenarios if rx.search(sc[1])]

    # paired episodes (same initial states for all scenarios)
    tmp_env = ShiftedEnv()
    episodes = sample_episodes(tmp_env, args.episodes, args.seed)

    print(f"policy: {policy_path}")
    print(f"episodes: {args.episodes}, seed: {args.seed}, scenarios: {len(scenarios)}")
    print(f"{'kind':<6} {'scenario':<26} {'succ@.05':>9} {'succ@.025':>9} {'reward':>9} {'pos_err':>9}")
    results = []
    for kind, name, space, group in scenarios:
        summary, ep_results = evaluate_scenario(policy, episodes, space, group)
        results.append(
            {
                "kind": kind,
                "name": name,
                "space": space.to_dict() if kind == "space" else None,
                "group": group.to_dict() if kind == "group" else None,
                "summary": summary,
                "episodes": ep_results,
            }
        )
        print(
            f"{kind:<6} {name:<26} {summary['success_final_0.05']:>9.3f} "
            f"{summary['success_final_0.025']:>9.3f} {summary['mean_reward']:>9.1f} "
            f"{summary['mean_final_pos_err']:>9.4f}"
        )

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "policy": str(policy_path.resolve()),
                    "episodes": args.episodes,
                    "seed": args.seed,
                    "suites": args.suite,
                    "results": results,
                },
                f,
                indent=2,
            )
        print(f"saved: {out}")


if __name__ == "__main__":
    main()
