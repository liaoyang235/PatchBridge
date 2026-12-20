#!/usr/bin/env python
"""Cross-engine (Genesis) base vs Agent-adapted policy comparison.

Runs the same MuJoCo-adapted Agent policy (reconstructed from saved DeepSeek
tool receipts) and the zero-shot base policy inside Genesis Physics on the same
scenario shifts / episodes, using the exact deployable realistic observation
layer from the native MuJoCo evaluation.

Run one Genesis process at a time (per robot) for memory safety:
  /data1/ly/venv_genesis/bin/python src/cross_engine_genesis_agent.py \
      --suite robot_assets --robot xarm7 --episodes 20 --seeds 0,1,2 \
      --out logs/cross_engine_genesis_agent_xarm7.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from agent.observation import EncoderFK, realistic_obs
from agent.scenarios import (
    build_combo_suite, build_main_suite, build_object_suite, build_robot_assets_suite
)
from cross_engine_genesis import GenesisPickCubeEnv
from policy_model import load_policy
from robot_envs.profiles import get_profile, sample_episode_for_profile


def resolve_scenario(suite: str, robot: str, scenario_name: Optional[str]):
    if suite == "robot_assets":
        suite_scens = build_robot_assets_suite()
        if scenario_name:
            for sc in suite_scens:
                if sc.name == scenario_name:
                    return sc
            raise KeyError(f"scenario {scenario_name} not found")
        for sc in suite_scens:
            if getattr(sc, "robot_id", None) == robot:
                return sc
        raise KeyError(f"no robot_assets scenario for robot {robot}")
    if suite == "main":
        suite_scens = build_main_suite()
        target = scenario_name or "01_space_and_nominal_object"
        for sc in suite_scens:
            if sc.name == target:
                return sc
        raise KeyError(f"scenario {target} not found")
    if suite == "combo":
        suite_scens = build_combo_suite()
    elif suite == "objects":
        suite_scens = build_object_suite()
    else:
        raise KeyError(f"unknown suite {suite}")
    if not scenario_name:
        raise KeyError(f"scenario name required for suite {suite}")
    for sc in suite_scens:
        if sc.name == scenario_name:
            return sc
    raise KeyError(f"scenario {scenario_name} not found in {suite}")


def _policy_paths(scenario, suite: str):
    base_path = getattr(scenario, "policy_path", None) or "logs/exported_policy/base_20m/policy.pt"
    if not Path(base_path).is_absolute():
        base_path = str(ROOT / base_path)
    pdir = ROOT / "logs" / "videos" / "sim2sim" / "policies" / suite
    agent_path = pdir / f"{scenario.name}.pt"
    agent_meta_path = pdir / f"{scenario.name}.json"
    meta = json.loads(agent_meta_path.read_text()) if agent_meta_path.exists() else {}
    return base_path, str(agent_path), meta


def _make_fake_env(env: GenesisPickCubeEnv):
    """Minimal base/data view so agent.observation.realistic_obs can be reused verbatim."""
    data = types.SimpleNamespace(
        xpos=np.zeros((env.mj_model.nbody, 3), dtype=np.float64),
        xquat=np.zeros((env.mj_model.nbody, 4), dtype=np.float64),
    )
    base = types.SimpleNamespace(
        model=env.mj_model,
        data=data,
        obj_body=env.obj_body,
        target_pos=env.target_pos,
        target_quat=env.target_quat,
    )
    return types.SimpleNamespace(base=base)


def _sync_fake_object(fake_env, obs_true):
    # Fields 9:16 of the 66-d observation are true box pos(world) + quat(wxyz).
    data = fake_env.base.data
    data.xpos[fake_env.base.obj_body] = obs_true[9:12]
    data.xquat[fake_env.base.obj_body] = obs_true[12:16]
    fake_env.base.target_pos = fake_env.base.target_pos  # set by caller


def evaluate_policy_genesis(
    env: GenesisPickCubeEnv,
    policy,
    scenario,
    profile,
    seeds,
    episodes_n: int,
    max_steps: int,
    encoder_offset_correction=None,
    action_transform=None,
):
    fk = EncoderFK(env.mj_model, profile)
    obs_bias = np.asarray(getattr(scenario, "obs_bias", (0.0, 0.0, 0.0)), dtype=np.float64)
    obs_noise_std = float(getattr(scenario, "obs_noise_std", 0.0))
    target_obs_offset = getattr(scenario.space_shift, "target_obs_offset", None)
    fake_env = _make_fake_env(env)
    init_pos = env.init_qpos[env.obj_qposadr:env.obj_qposadr + 3].copy()
    all_results = []
    per_seed = []
    for seed in seeds:
        rng_ep = np.random.default_rng(seed)
        episodes = [sample_episode_for_profile(rng_ep, init_pos, profile) for _ in range(episodes_n)]
        for ep_i, (bp, tp) in enumerate(episodes):
            if action_transform is not None and hasattr(action_transform, "reset"):
                action_transform.reset()
            obs_true = env.reset(box_pos=bp, target_pos=tp)
            fake_env.base.target_pos = env.target_pos
            fake_env.base.target_quat = env.target_quat
            rng = np.random.default_rng(seed * 100000 + ep_i + 12345)
            _sync_fake_object(fake_env, obs_true)
            obs = realistic_obs(
                fake_env, obs_true, obs_bias, obs_noise_std, rng, fk,
                target_obs_offset=target_obs_offset,
                encoder_offset_correction=encoder_offset_correction,
            )
            best_err = 1e9
            err = 99.0
            done = False
            steps = 0
            for t in range(max_steps):
                with torch.no_grad():
                    action = policy(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
                if action_transform is not None:
                    action = np.asarray(action_transform(action, obs, t), dtype=np.float64)
                err, obs_true = env.step(action)
                best_err = min(best_err, float(err))
                steps = t + 1
                if err > 1.0 or not np.all(np.isfinite(obs_true)):
                    done = True
                    break
                _sync_fake_object(fake_env, obs_true)
                obs = realistic_obs(
                    fake_env, obs_true, obs_bias, obs_noise_std, rng, fk,
                    target_obs_offset=target_obs_offset,
                    encoder_offset_correction=encoder_offset_correction,
                )
            all_results.append({
                "seed": int(seed),
                "episode": int(ep_i),
                "final_err": float(err),
                "best_err": float(best_err),
                "steps": int(steps),
                "done": bool(done),
                "success": bool(err < 0.05),
            })
        sr = [r for r in all_results if r["seed"] == seed]
        per_seed.append({
            "seed": int(seed),
            "success_final_0.05": float(np.mean([r["success"] for r in sr])),
            "mean_final_err": float(np.mean([r["final_err"] for r in sr])),
        })
    return {
        "success_final_0.05": float(np.mean([r["success"] for r in all_results])),
        "success_episodes": int(sum(r["success"] for r in all_results)),
        "mean_final_err": float(np.mean([r["final_err"] for r in all_results])),
        "mean_best_err": float(np.mean([r["best_err"] for r in all_results])),
        "mean_steps": float(np.mean([r["steps"] for r in all_results])),
        "per_seed": per_seed,
        "results": all_results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="robot_assets")
    ap.add_argument("--robot", default="xarm7")
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--policies", default="base,agent")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    scenario = resolve_scenario(args.suite, args.robot, args.scenario)
    robot = getattr(scenario, "robot_id", None) or args.robot
    profile = get_profile(robot)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    base_path, agent_path, agent_meta = _policy_paths(scenario, args.suite)
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]

    t0 = time.time()
    env = GenesisPickCubeEnv(
        robot_profile=robot,
        xml_path=profile.xml_path,
        space_shift=getattr(scenario, "space_shift", None),
        group_shift=getattr(scenario, "group_shift", None),
        object_spec=getattr(scenario, "object_spec", None),
    )
    print(f"[agent-ce] env built in {time.time()-t0:.1f}s robot={robot} scenario={scenario.name}")

    out = {
        "engine": "genesis_cpu",
        "suite": args.suite,
        "scenario": scenario.name,
        "robot": robot,
        "episodes": args.episodes,
        "seeds": seeds,
        "max_steps": args.max_steps,
        "space_shift": scenario.space_shift.to_dict() if hasattr(scenario.space_shift, "to_dict") else str(scenario.space_shift),
        "group_shift": scenario.group_shift.to_dict() if hasattr(scenario.group_shift, "to_dict") else str(scenario.group_shift),
        "obs_bias": list(getattr(scenario, "obs_bias", (0.0, 0.0, 0.0))),
        "obs_noise_std": float(getattr(scenario, "obs_noise_std", 0.0)),
        "base_policy": base_path,
        "agent_policy": agent_path,
        "agent_policy_source": agent_meta.get("policy_source"),
        "encoder_offset_correction": agent_meta.get("encoder_offset_correction"),
        "policies": {},
    }
    for pname in policies:
        tp0 = time.time()
        if pname == "base":
            policy_path = base_path
            corr = None
        elif pname == "agent":
            policy_path = agent_path
            if not Path(policy_path).exists():
                raise FileNotFoundError(f"missing reconstructed agent policy {policy_path}")
            corr = agent_meta.get("encoder_offset_correction")
            # The same evaluator applies the calibrated encoder offset correction
            # to agent observations; base has no calibration.
        else:
            raise ValueError(f"unknown policy {pname}")
        policy = load_policy(policy_path)
        res = evaluate_policy_genesis(
            env, policy, scenario, profile, seeds, args.episodes, args.max_steps,
            encoder_offset_correction=corr,
        )
        res["policy"] = policy_path
        res["encoder_offset_correction"] = None if corr is None else list(corr)
        out["policies"][pname] = res
        print(
            f"[agent-ce] {pname:5s} robot={robot} success={res['success_final_0.05']:.3f} "
            f"mean_err={res['mean_final_err']:.4f} elapsed={time.time()-tp0:.1f}s",
            flush=True,
        )
    out["elapsed_sec"] = round(time.time() - t0, 2)

    if args.out:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = ROOT / out_path
    else:
        out_path = ROOT / "logs" / f"cross_engine_genesis_agent_{args.suite}_{robot}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=str))
    print(f"[agent-ce] saved {out_path}")


if __name__ == "__main__":
    main()
