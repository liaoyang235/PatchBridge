#!/usr/bin/env python
"""Re-evaluate MuJoCo-transferred Agent policies in Genesis on the 60-episode
official split (20 eps x seeds 0/1/2) used by the strict-confirm online runs."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cross_engine_genesis import GenesisPickCubeEnv
from cross_engine_genesis_agent import evaluate_policy_genesis, resolve_scenario
from policy_model import load_policy
from robot_envs.profiles import get_profile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["combo", "objects", "main", "robot_assets"])
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--robot", default="panda")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    scenario = resolve_scenario(args.suite, args.robot, args.scenario)
    robot = getattr(scenario, "robot_id", None) or args.robot
    profile = get_profile(robot)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.suite in ("combo", "objects"):
        short = "_".join(scenario.name.split("_")[:2])
        meta_path = ROOT / "logs" / f"cross_engine_{args.suite}_agent_{short}.json"
    elif args.suite == "robot_assets":
        meta_path = ROOT / "logs" / f"cross_engine_genesis_agent_robot_assets_{robot}.json"
    else:
        meta_path = ROOT / "logs" / f"cross_engine_genesis_agent_main_{robot}.json"
    meta = json.loads(meta_path.read_text())
    policy_path = meta.get("agent_policy")
    if not policy_path:
        raise KeyError(f"agent_policy missing in {meta_path}")
    if not Path(policy_path).is_absolute():
        policy_path = str(ROOT / policy_path)
    policy = load_policy(policy_path)
    corr = meta.get("encoder_offset_correction")
    env = GenesisPickCubeEnv(
        robot_profile=robot,
        xml_path=profile.xml_path,
        space_shift=getattr(scenario, "space_shift", None),
        group_shift=getattr(scenario, "group_shift", None),
        object_spec=getattr(scenario, "object_spec", None),
    )
    t0 = time.time()
    res = evaluate_policy_genesis(
        env, policy, scenario, profile, seeds, args.episodes, args.max_steps,
        encoder_offset_correction=corr,
    )
    out = {
        "engine": "genesis_cpu",
        "sim_dt": 0.002,
        "suite": args.suite,
        "scenario": scenario.name,
        "robot": robot,
        "episodes": args.episodes,
        "seeds": seeds,
        "max_steps": args.max_steps,
        "agent_policy": policy_path,
        "agent_policy_source": meta.get("agent_policy_source"),
        "agent_meta_source": str(meta_path.relative_to(ROOT)),
        "encoder_offset_correction": corr,
        "success_final_0.05": res["success_final_0.05"],
        "mean_final_err": res["mean_final_err"],
        "per_seed": res["per_seed"],
        "results": res["results"],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({"scenario": scenario.name, "success": res["success_final_0.05"],
                      "mean_err": res["mean_final_err"], "elapsed": out["elapsed_sec"]}), flush=True)


if __name__ == "__main__":
    main()
