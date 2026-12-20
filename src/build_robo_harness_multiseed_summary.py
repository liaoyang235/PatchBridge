#!/usr/bin/env python
"""Aggregate Robo-Harness K1 formal unified-workflow runs across seeds 0/1/2."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
PROFILES = [
    ("panda", None, "formal_panda_nominal_seed{s}"),
    ("xarm7", "robot_asset_01_xarm7", "formal_xarm7_seed{s}"),
    ("kinova_gen3", "robot_asset_02_kinova_gen3", "formal_kinova_gen3_seed{s}"),
    ("kuka_iiwa_14", "robot_asset_03_kuka_iiwa_14", "formal_kuka_iiwa_14_seed{s}"),
    ("flexiv_rizon4", "robot_asset_04_flexiv_rizon4", "formal_flexiv_rizon4_seed{s}"),
    ("franka_fr3", "robot_asset_05_franka_fr3", "formal_franka_fr3_seed{s}"),
    ("unitree_g1", "robot_asset_06_unitree_g1", "formal_unitree_g1_seed{s}"),
]


def classify(row):
    term = str(row.get("termination") or "")
    if row.get("success"):
        return "success"
    if term == "budget" or (row.get("max_calls") and int(row.get("llm_calls", 0)) >= int(row["max_calls"])):
        return "call_budget"
    if term in ("native_episode_ended", "horizon"):
        return "horizon"
    if term == "model_ended_attempt":
        return "model_ended_attempt"
    return term or "other"


def main():
    out_rows = []
    profiles = {}
    for robot, scenario, tag_fmt in PROFILES:
        seeds = []
        for s in (0, 1, 2):
            tag = tag_fmt.format(s=s)
            summ = LOGS / "robo_harness" / tag / "summary.json"
            if not summ.exists():
                print(f"MISSING {tag}")
                continue
            d = json.loads(summ.read_text())
            r = d["results"][0]
            rr = r.get("result", {})
            row = {
                "seed": s,
                "tag": tag,
                "success": bool(r["success"]),
                "final_err": float(r["final_err"]),
                "llm_calls": int(r["llm_calls"]),
                "native_steps": int(r["native_steps"]),
                "elapsed_sec": float(r["elapsed_sec"]),
                "termination": rr.get("termination") or rr.get("reason"),
                "tool_errors": int(r.get("tool_errors", 0)),
                "missing_tool_calls": int(rr.get("missing_tool_calls", 0)),
                "tool_execution_errors": int(r.get("tool_execution_errors", 0)),
                "failure_class": classify({**r, "termination": rr.get("termination") or rr.get("reason")}),
                "summary_path": str(summ.relative_to(ROOT)),
            }
            seeds.append(row)
            out_rows.append({"robot": robot, "scenario": scenario, **row})
        if seeds:
            profiles[robot] = {
                "scenario": scenario,
                "seeds": seeds,
                "success_rate": float(np.mean([r["success"] for r in seeds])),
                "mean_final_err": float(np.mean([r["final_err"] for r in seeds])),
                "mean_llm_calls": float(np.mean([r["llm_calls"] for r in seeds])),
                "mean_native_steps": float(np.mean([r["native_steps"] for r in seeds])),
                "mean_elapsed_sec": float(np.mean([r["elapsed_sec"] for r in seeds])),
                "success_by_seed": [r["success"] for r in seeds],
                "complete_3_seeds": len(seeds) == 3,
            }
    robot_rows = [r for r in out_rows if r["scenario"] is not None]
    taxonomy = {}
    for r in out_rows:
        taxonomy[r["failure_class"]] = taxonomy.get(r["failure_class"], 0) + 1
    summary = {
        "harness": "robo-harness-k1",
        "model": "deepseek-flash",
        "workflow": "unified identical camera/target/prompt across profiles; max_steps=600, max_calls=90, output=7200",
        "profiles": profiles,
        "rows": out_rows,
        "overall": {
            "n_episodes": len(out_rows),
            "successes": int(sum(r["success"] for r in out_rows)),
            "success_rate": float(np.mean([r["success"] for r in out_rows])) if out_rows else None,
            "mean_final_err": float(np.mean([r["final_err"] for r in out_rows])) if out_rows else None,
            "mean_llm_calls": float(np.mean([r["llm_calls"] for r in out_rows])) if out_rows else None,
            "mean_native_steps": float(np.mean([r["native_steps"] for r in out_rows])) if out_rows else None,
        },
        "robot_assets_only": {
            "n_episodes": len(robot_rows),
            "successes": int(sum(r["success"] for r in robot_rows)),
            "success_rate": float(np.mean([r["success"] for r in robot_rows])) if robot_rows else None,
            "mean_final_err": float(np.mean([r["final_err"] for r in robot_rows])) if robot_rows else None,
        },
        "failure_taxonomy": taxonomy,
    }
    out = LOGS / "robo_harness_multiseed_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("overall", "robot_assets_only", "failure_taxonomy")}, indent=2))
    for robot, p in profiles.items():
        print(robot, "success", p["success_by_seed"], "rate", round(p["success_rate"], 3),
              "calls", round(p["mean_llm_calls"], 1), "steps", round(p["mean_native_steps"], 1))


if __name__ == "__main__":
    main()
