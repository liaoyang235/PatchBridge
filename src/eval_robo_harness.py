#!/usr/bin/env python
"""Evaluate Robo-Harness K1 (frozen VLM + sensor-only tools) on our PickCube sim.

Uses the unified PickCubeHarnessAdapter for every robot profile.  No per-robot
prompts, parameter tuning or adapter overrides are applied.

Example:
  source /data1/ly/claude.sh
  MUJOCO_GL=egl PYTHONPATH="$PYTHONPATH:<repo>/third_party/robo_harness_k1/src" \
    /data1/ly/venv_genesis/bin/python src/eval_robo_harness.py \
      --robot panda --episodes 1 --seed 0 --max-calls 60
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
K1_SRC = ROOT / "third_party" / "robo_harness_k1" / "src"
if str(K1_SRC) not in sys.path:
    sys.path.insert(0, str(K1_SRC))

from agent.scenarios import build_main_suite, build_robot_assets_suite  # noqa: E402
from robot_envs.profiles import get_profile, sample_episode_for_profile  # noqa: E402
from robo_harness_adapter import PickCubeHarnessAdapter  # noqa: E402
from robo_harness.runtime import run_agent  # noqa: E402


def find_scenario(name: Optional[str]):
    if not name:
        return None
    for s in build_main_suite() + build_robot_assets_suite():
        if s.name == name:
            return s
    raise KeyError(f"unknown scenario: {name}")


def unique_dir(base: Path) -> Path:
    if not base.exists():
        base.mkdir(parents=True)
        return base
    for i in range(1, 100):
        cand = base.with_name(base.name + f"_r{i}")
        if not cand.exists():
            cand.mkdir(parents=True)
            return cand
    raise RuntimeError(f"cannot create unique output dir under {base.parent}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="panda")
    ap.add_argument("--scenario", default=None, help="optional scenario name (main/robot_assets suite)")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--max-calls", type=int, default=80)
    ap.add_argument("--history-rounds", type=int, default=8)
    ap.add_argument("--history-image-rounds", type=int, default=1)
    ap.add_argument("--region-tools", action="store_true")
    ap.add_argument("--no-completion-feedback", action="store_true")
    ap.add_argument("--model", default=os.environ.get("ROBO_HARNESS_MODEL", "deepseek-flash"))
    ap.add_argument("--base-url", default=os.environ.get("ROBO_HARNESS_BASE_URL", "https://api.deepseek.com/v1"))
    ap.add_argument("--api-key", default=os.environ.get("ROBO_HARNESS_API_KEY"))
    ap.add_argument("--out-root", default=str(ROOT / "logs" / "robo_harness"))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--smoke", action="store_true", help="adapter-only smoke; no API call")
    ap.add_argument("--request-timeout", type=float, default=180.0)
    ap.add_argument("--max-output-tokens", type=int, default=7200)
    ap.add_argument("--truncation-max-output-tokens", type=int, default=7200)
    args = ap.parse_args()

    scenario = find_scenario(args.scenario)
    robot = args.robot
    if scenario is not None and getattr(scenario, "robot_id", None):
        robot = scenario.robot_id
    profile = get_profile(robot)
    api_key = args.api_key
    if not args.smoke and not api_key:
        api_key = (
            os.environ.get("ANTHROPIC_AUTH_TOKEN")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("DEEPSEEK_API_KEY")
        )
    if not args.smoke and not api_key:
        raise SystemExit("Set ANTHROPIC_AUTH_TOKEN / OPENAI_API_KEY or pass --api-key for non-smoke runs")

    tag = args.tag or (
        (scenario.name if scenario is not None else f"{robot}_nominal")
        + f"_seed{args.seed}_ep{args.episodes}"
    )
    out_root = Path(args.out_root) / tag
    summary_path = out_root / "summary.json"

    # Sample benchmark episodes with the same deterministic rng as other suites.
    probe = PickCubeHarnessAdapter(robot_profile=robot, scenario=scenario, seed=args.seed,
                                   max_steps=args.max_steps)
    rng = np.random.default_rng(args.seed)
    episodes = [
        sample_episode_for_profile(rng, probe.base.init_obj_pos, profile)
        for _ in range(args.episodes)
    ]
    probe.close()

    results = []
    t_all = time.time()
    for ep_i, (bp, tp) in enumerate(episodes):
        ep_dir = unique_dir(out_root / f"ep{ep_i:02d}")
        adapter = PickCubeHarnessAdapter(
            robot_profile=robot,
            scenario=scenario,
            seed=args.seed,
            max_steps=args.max_steps,
            box_pos=bp,
            target_pos=tp,
        )
        init_obs = adapter.observe()
        (ep_dir / "initial_meta.json").write_text(json.dumps({
            "robot": robot,
            "scenario": scenario.name if scenario is not None else None,
            "seed": args.seed,
            "episode": ep_i,
            "box_pos": np.asarray(bp).tolist(),
            "target_pos": np.asarray(tp).tolist(),
            "instruction": adapter.instruction,
            "cameras": list(init_obs["vision"]),
            "robot_profile": profile.name,
        }, indent=2))
        ep_start = time.time()
        if args.smoke:
            # Check tool-free motion/observation only.
            r = adapter.move("arm", [0.0, 0.0, -0.02], steps=5)
            res = {
                "smoke": True,
                "native_success": adapter.success(),
                "native_steps": adapter.frame,
                "arm_keys": sorted(adapter.observe()["arms"]["arm"]),
                "last_move": r,
            }
        else:
            base_url = args.base_url.rstrip("/")
            res = run_agent(
                adapter,
                ep_dir,
                base_url,
                api_key,
                model=args.model,
                max_calls=args.max_calls,
                history_rounds=args.history_rounds,
                history_image_rounds=args.history_image_rounds,
                motion_tools=True,
                arrival_guard=True,
                tracking_backend="lk",
                tracking_device="cpu",
                region_tools=args.region_tools,
                completion_feedback=not args.no_completion_feedback,
                max_output_tokens=args.max_output_tokens,
                truncation_max_output_tokens=args.truncation_max_output_tokens,
            )
        # Final hidden evaluation metrics (not exposed to the actor).
        box_pos = np.asarray(adapter.base.data.xpos[adapter.base.obj_body], dtype=np.float64)
        target = getattr(adapter.env, "target_pos_true", adapter.base.target_pos)
        final_err = float(np.linalg.norm(np.asarray(target) - box_pos))
        adapter.close()
        row = {
            "episode": ep_i,
            "success": bool(adapter.success()) if not args.smoke else False,
            "final_err": final_err,
            "native_steps": int(res.get("native_steps", 0)) if not args.smoke else res.get("native_steps"),
            "llm_calls": args.max_calls if args.smoke else int(res.get("llm_calls", 0)),
            "tool_errors": int(res.get("tool_errors", 0)) if not args.smoke else 0,
            "tool_execution_errors": int(res.get("tool_execution_errors", 0)) if not args.smoke else 0,
            "elapsed_sec": round(time.time() - ep_start, 2),
            "episode_dir": str(ep_dir),
            "result": res,
        }
        # Compute actual success before adapter.close (success method remains valid).
        if not args.smoke:
            row["success"] = bool(np.linalg.norm(np.asarray(target) - box_pos) < 0.05)
        results.append(row)
        print(json.dumps({
            "episode": ep_i,
            "success": row["success"],
            "final_err": round(final_err, 4),
            "native_steps": row["native_steps"],
            "llm_calls": row["llm_calls"],
            "tool_errors": row["tool_errors"],
            "elapsed_sec": row["elapsed_sec"],
            "dir": str(ep_dir),
        }), flush=True)
        summary = {
            "harness": "robo-harness-k1",
            "robot": robot,
            "scenario": scenario.name if scenario is not None else None,
            "seed": args.seed,
            "episodes": args.episodes,
            "max_steps": args.max_steps,
            "max_calls": args.max_calls,
            "model": args.model,
            "base_url": args.base_url,
            "success_rate": float(np.mean([r["success"] for r in results])) if results else 0.0,
            "mean_final_err": float(np.mean([r["final_err"] for r in results])) if results else None,
            "mean_llm_calls": float(np.mean([r["llm_calls"] for r in results])) if results else None,
            "mean_native_steps": float(np.mean([r["native_steps"] for r in results])) if results else None,
            "elapsed_sec": round(time.time() - t_all, 2),
            "results": results,
        }
        summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({"summary": str(summary_path), "success_rate": summary["success_rate"],
                      "mean_final_err": summary["mean_final_err"]}, indent=2))


if __name__ == "__main__":
    main()
