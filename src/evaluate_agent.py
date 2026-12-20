#!/usr/bin/env python
"""Evaluate the calibration Agent (rule baseline or OpenAI tool-calling) over
scenarios with a shared patch library and shared workspace calibration.

Usage:
  python src/evaluate_agent.py --provider rule --episodes 20 --seed 0 \
      --out logs/agent_eval_rule.json
  OPENAI_API_KEY=... python src/evaluate_agent.py --provider openai \
      --model gpt-4o-mini --episodes 20
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from agent.observation import evaluate_scenario_realistic
from agent.providers.openai_compat import OpenAICompatProvider
from agent.providers.openai_responses import OpenAIResponsesProvider
from agent.providers.rule_agent import RuleAgentProvider
from agent.runtime import AgentRuntime
from agent.scenarios import (build_combo_suite, build_delay_scenario, build_main_suite,
                             build_object_suite, build_robot_suite,
                             build_robot_assets_suite)
from agent.tools.toolkit import build_registry
from agent.workspace import AgentWorkspace
from patch_library import PatchLibrary
from perturb import ShiftedEnv
from robot_envs.profiles import get_profile
from policy_model import load_policy
from shift_baseline import evaluate_scenario, sample_episodes


def make_provider(args):
    if args.provider == "rule":
        return RuleAgentProvider(reuse_threshold=args.reuse_threshold, verify_episodes=args.verify_episodes)
    if args.provider == "openai":
        if getattr(args, "wire_api", "chat") == "responses":
            return OpenAIResponsesProvider(
                model=args.model, api_key=args.api_key, base_url=args.base_url,
                reasoning_effort=getattr(args, "reasoning_effort", "low"),
                timeout=getattr(args, "llm_timeout", 120.0),
            )
        return OpenAICompatProvider(model=args.model, api_key=args.api_key, base_url=args.base_url,
                                    timeout=getattr(args, "llm_timeout", 180.0))
    raise ValueError(args.provider)


def run_scenario(scenario, library, shared_space, official_episodes, base_policy,
                 args, run_root: Path, registry):
    run_dir = run_root / "runs" / scenario.name
    run_dir.mkdir(parents=True, exist_ok=True)
    scenario_policy_path = getattr(scenario, "policy_path", None) or args.policy
    if getattr(scenario, "policy_path", None):
        base_policy = load_policy(scenario_policy_path)
    workspace = AgentWorkspace(
        scenario=scenario,
        library=library,
        base_policy_path=scenario_policy_path,
        run_dir=run_dir,
        shared_space=shared_space,
        eval_seed=args.seed,
        verify_seed=args.seed + 1000,
        verify_episode_count=max(args.verify_episodes, 5),
        confirm_episode_count=getattr(args, "confirm_episodes", None),
        plateau_rounds=getattr(args, "plateau_rounds", None),
        budget_limits={
            "max_tool_calls": args.max_tool_calls,
            "max_probe_calls": args.max_probe_calls,
            "max_verify_episodes": args.max_verify_episodes,
            "max_fallback_rounds": args.max_fallback_rounds,
            "max_llm_calls": args.max_llm_calls,
            "max_tokens": args.max_tokens,
        },
    )
    if workspace.robot_profile.name != "panda":
        scenario_episodes = sample_episodes(
            ShiftedEnv(robot_profile=workspace.robot_profile), len(official_episodes), args.seed
        )
    else:
        scenario_episodes = official_episodes
    if getattr(scenario, "realistic_obs", False):
        base_summary, _ = evaluate_scenario_realistic(
            base_policy, scenario_episodes, scenario.space_shift, scenario.group_shift,
            obs_bias=scenario.obs_bias, obs_noise_std=scenario.obs_noise_std, seed=args.seed,
            object_spec=getattr(scenario, "object_spec", None),
            robot_mount=getattr(scenario, "robot_mount", None),
            robot_profile=workspace.robot_profile,
        )
    else:
        base_summary, _ = evaluate_scenario(base_policy, scenario_episodes, scenario.space_shift, scenario.group_shift,
                                            object_spec=getattr(scenario, "object_spec", None),
                                            robot_mount=getattr(scenario, "robot_mount", None),
                                            robot_profile=workspace.robot_profile)
    t0 = time.time()
    provider = make_provider(args)
    runtime = AgentRuntime(registry, provider, workspace, run_dir=run_dir,
                           profile=args.profile, max_steps=args.max_steps)
    summary = runtime.run(scenario.instruction)
    elapsed = time.time() - t0
    if getattr(scenario, "realistic_obs", False):
        final_summary, _ = evaluate_scenario_realistic(
            workspace.active_policy, scenario_episodes, scenario.space_shift, scenario.group_shift,
            obs_bias=scenario.obs_bias, obs_noise_std=scenario.obs_noise_std, seed=args.seed,
            encoder_offset_correction=workspace.encoder_offset_correction,
            object_spec=getattr(scenario, "object_spec", None),
            robot_mount=getattr(scenario, "robot_mount", None),
            mount_adaptation=workspace.mount_adaptation,
            robot_profile=workspace.robot_profile,
        )
    else:
        final_summary, _ = evaluate_scenario(workspace.active_policy, scenario_episodes,
                                             scenario.space_shift, scenario.group_shift,
                                             object_spec=getattr(scenario, "object_spec", None),
                                             robot_mount=getattr(scenario, "robot_mount", None),
                                             mount_adaptation=workspace.mount_adaptation,
                                             robot_profile=workspace.robot_profile)
    # library entries created/valid in this scenario?
    receipts = runtime.executor.receipts
    tool_counts: Dict[str, int] = {}
    safety_denials = 0
    for r in receipts:
        tool_counts[r["tool"]] = tool_counts.get(r["tool"], 0) + 1
        if r["result"].get("code") == "SAFETY_DENIED":
            safety_denials += 1
    # Pre-execution safety denials return before receipts are appended; include audit log.
    safety_denials = max(
        safety_denials,
        sum(1 for a in getattr(workspace.safety, "audit_log", []) if not a.get("allowed", True)),
    )
    result = {
        "scenario": scenario.name,
        "notes": scenario.notes,
        "instruction": scenario.instruction,
        "base_success_0.05": float(base_summary["success_final_0.05"]),
        "agent_success_0.05": float(final_summary["success_final_0.05"]),
        "agent_success_0.025": float(final_summary["success_final_0.025"]),
        "agent_mean_reward": float(final_summary["mean_reward"]),
        "finish_payload": workspace.finish_payload,
        "space_calibrated": bool(workspace.space_calibrated),
        "active_policy_source": workspace.active_policy_source,
        "active_entry_id": workspace.active_entry_id,
        "tool_calls": len(receipts),
        "tool_counts": tool_counts,
        "safety_denials": safety_denials,
        "budget_used": workspace.budget.used,
        "theta_space_summary": None if workspace.theta_space_est is None else {
            "delay": workspace.theta_space_est.get("action_delay_steps"),
            "zero_offset": [round(float(x), 4) for x in workspace.theta_space_est.get("zero_offset", [])],
            "kp_scale_mean": round(float(np.mean(workspace.theta_space_est.get("kp_scale", [1.0]))), 3),
        },
        "theta_group_summary": None if workspace.theta_group_est is None else {
            k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in workspace.theta_group_est.items()
            if k in ("mass_kg", "friction_ratio", "stiffness_N_per_m", "slip_ratio", "lifted", "mass_confidence")
        },
        "elapsed_sec": elapsed,
        "runtime_summary": summary,
    }
    return result, workspace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="rule", choices=["rule", "openai"])
    ap.add_argument("--suite", default="main", choices=["main", "combo", "objects", "robots", "robot_assets"])
    ap.add_argument("--only", default="", help="optional comma-separated scenario name substrings")
    ap.add_argument("--policy", default="logs/exported_policy/base_20m/policy.pt")
    ap.add_argument("--profile", default="full", choices=["full", "calibrate", "repair", "clean"])
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify_episodes", type=int, default=10)
    ap.add_argument("--confirm_episodes", type=int, default=20)
    ap.add_argument("--reuse_threshold", type=float, default=1.2)
    ap.add_argument("--max_steps", type=int, default=160)
    ap.add_argument("--max_tool_calls", type=int, default=120)
    ap.add_argument("--max_probe_calls", type=int, default=20)
    ap.add_argument("--max_verify_episodes", type=int, default=300)
    ap.add_argument("--max_fallback_rounds", type=int, default=20)
    ap.add_argument("--plateau_rounds", type=int, default=3)
    ap.add_argument("--max_llm_calls", type=int, default=120)
    ap.add_argument("--max_tokens", type=int, default=1500000)
    ap.add_argument("--sensor_noise", type=float, default=0.0)
    ap.add_argument("--model", default="gpt-6.3-astra")
    ap.add_argument("--wire_api", default="responses", choices=["responses", "chat"])
    ap.add_argument("--reasoning_effort", default="low")
    ap.add_argument("--llm_timeout", type=float, default=120.0)
    ap.add_argument("--api_key", default=None)
    ap.add_argument("--base_url", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--run_dir", default=None)
    args = ap.parse_args()

    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_root = Path(args.run_dir or f"logs/agent_eval/{args.provider}_{stamp}")
    if run_root.exists() and (args.run_dir or args.out is None):
        import shutil
        shutil.rmtree(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    library = PatchLibrary(run_root / "patch_library")
    registry = build_registry()
    base_policy = load_policy(args.policy)

    official_episodes = sample_episodes(ShiftedEnv(), args.episodes, args.seed)
    shared_space: Dict[str, Any] = {}
    results: List[Dict[str, Any]] = []

    print(f"provider={args.provider} profile={args.profile} episodes={args.episodes} seed={args.seed}")
    print(f"{'scenario':<38} {'base':>5} {'agent':>5} {'probe':>5} {'verify_ep':>9} {'fb':>2} {'calls':>5} {'status':<10}")
    if args.suite == "combo":
        suite = build_combo_suite(sensor_noise=args.sensor_noise)
    elif args.suite == "objects":
        suite = build_object_suite(sensor_noise=args.sensor_noise)
    elif args.suite == "robots":
        suite = build_robot_suite(sensor_noise=args.sensor_noise)
    elif args.suite == "robot_assets":
        suite = build_robot_assets_suite(sensor_noise=args.sensor_noise)
    else:
        suite = build_main_suite(sensor_noise=args.sensor_noise)
    only_tokens = [t.strip() for t in str(getattr(args, "only", "") or "").split(",") if t.strip()]
    if only_tokens:
        suite = [s for s in suite if any(tok in s.name for tok in only_tokens)]
        if not suite:
            raise SystemExit(f"--only matched no scenarios: {only_tokens}")
    for scenario in suite:
        res, ws = run_scenario(scenario, library, shared_space, official_episodes,
                               base_policy, args, run_root, registry)
        results.append(res)
        status = (ws.finish_payload or {}).get("status", "incomplete")
        print(
            f"{scenario.name:<38} {res['base_success_0.05']:>5.2f} {res['agent_success_0.05']:>5.2f} "
            f"{int(res['budget_used'].get('max_probe_calls', 0)):>5d} "
            f"{int(res['budget_used'].get('max_verify_episodes', 0)):>9d} "
            f"{int(res['budget_used'].get('max_fallback_rounds', 0)):>2d} "
            f"{res['tool_calls']:>5d} {str(status):<10}"
        )

    if args.suite == "main" and (not only_tokens or any(tok in "delay_2_steps_limited" for tok in only_tokens)):
        # standalone delay scenario with fresh library/space
        delay_scenario = build_delay_scenario(sensor_noise=args.sensor_noise)
        delay_library = PatchLibrary(run_root / "patch_library_delay")
        delay_res, delay_ws = run_scenario(delay_scenario, delay_library, {}, official_episodes,
                                           base_policy, args, run_root, registry)
        results.append(delay_res)
        status = (delay_ws.finish_payload or {}).get("status", "incomplete")
        print(
            f"{delay_scenario.name:<38} {delay_res['base_success_0.05']:>5.2f} {delay_res['agent_success_0.05']:>5.2f} "
            f"{int(delay_res['budget_used'].get('max_probe_calls', 0)):>5d} "
            f"{int(delay_res['budget_used'].get('max_verify_episodes', 0)):>9d} "
            f"{int(delay_res['budget_used'].get('max_fallback_rounds', 0)):>2d} "
            f"{delay_res['tool_calls']:>5d} {str(status):<10}"
        )

    summary = {
        "provider": args.provider,
        "profile": args.profile,
        "episodes": args.episodes,
        "seed": args.seed,
        "sensor_noise": args.sensor_noise,
        "run_root": str(run_root),
        "results": results,
        "library_entries": library.summary(),
        "mean_base_success": float(np.mean([r["base_success_0.05"] for r in results])),
        "mean_agent_success": float(np.mean([r["agent_success_0.05"] for r in results])),
        "total_probe_calls": int(sum(r["budget_used"].get("max_probe_calls", 0) for r in results)),
        "total_tool_calls": int(sum(r["tool_calls"] for r in results)),
        "total_safety_denials": int(sum(r["safety_denials"] for r in results)),
    }
    out = Path(args.out or run_root / "eval_summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nmean base={summary['mean_base_success']:.3f} mean agent={summary['mean_agent_success']:.3f} "
          f"probe_calls={summary['total_probe_calls']} tool_calls={summary['total_tool_calls']} "
          f"safety_denials={summary['total_safety_denials']}")
    print(f"saved: {out}")
    print(f"run_root: {run_root}")


if __name__ == "__main__":
    main()
