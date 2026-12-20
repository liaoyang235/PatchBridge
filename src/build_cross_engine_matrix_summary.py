#!/usr/bin/env python
"""Aggregate cross-robot x group/object online adaptation matrix logs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
ROBOTS = ["xarm7", "kuka_iiwa_14", "kinova_gen3", "unitree_g1"]
SCENARIOS = [
    ("combo", "combo_01", "combo_01_light_slippery_kp_zero_camera"),
    ("combo", "combo_03", "combo_03_heavy_rough_zero_camera"),
    ("objects", "obj_02", "obj_02_large_green_cube"),
    ("objects", "obj_06", "obj_06_heavy_red_cube"),
]


def main():
    rows = {}
    for robot in ROBOTS:
        for suite, short, scen in SCENARIOS:
            f = LOGS / f"cross_engine_matrix_{robot}_{short}.json"
            if not f.exists():
                continue
            d = json.loads(f.read_text())
            oc = d["online_calibration"]
            pols = d["policies"]
            accepted_names = []
            for h in oc.get("search_history", []):
                for t in h.get("confirm_trials", []):
                    if t.get("accepted"):
                        accepted_names.append(t["name"])
            rows[f"{robot}__{short}"] = {
                "robot": robot,
                "suite": suite,
                "scenario": scen,
                "short": short,
                "episodes": d.get("episodes"),
                "seeds": d.get("seeds"),
                "base": float(pols["base"]["success_final_0.05"]),
                "base_mean_err": float(pols["base"]["mean_final_err"]),
                "online_adapted": float(pols["online_adapted"]["success_final_0.05"]),
                "online_mean_err": float(pols["online_adapted"]["mean_final_err"]),
                "online_accepted": bool(oc.get("accepted")),
                "analytic_accepted": bool(oc.get("analytic_accepted")),
                "space_obs_accepted": bool(oc.get("space_obs_accepted", oc.get("analytic_accepted", False))),
                "group_analytic_accepted": bool(oc.get("group_analytic_accepted", False)),
                "selected_initial_candidate": oc.get("selected_initial_candidate"),
                "theta_group_est": oc.get("theta_group_est"),
                "group_probe_info": oc.get("group_probe_info"),
                "final_source": oc.get("final_source"),
                "holdout_final_ok": (oc.get("holdout_validation") or {}).get("final_ok"),
                "holdout_final_source": (oc.get("holdout_validation") or {}).get("final_source"),
                "search_accepted": any(accepted_names),
                "accepted_candidates": accepted_names,
                "accept_reason": (
                    "search" if accepted_names else
                    ((oc.get("selected_initial_candidate") or "analytic") if oc.get("accepted") else "rejected")
                ),
                "confirm_episodes_total": d.get("confirm_episodes_total"),
                "acceptance_rule": d.get("acceptance_rule"),
                "theta_space_kp_scale": oc.get("theta_space", {}).get("kp_scale"),
                "source_file": str(f.relative_to(ROOT)),
                "ablation": {
                    k: {"success": float(pols[k]["success_final_0.05"]),
                        "mean_err": float(pols[k]["mean_final_err"])}
                    for k in ("base", "online_adapted") if k in pols
                },
            }
    if not rows:
        raise SystemExit("no matrix result files found")
    by_robot = {}
    for r in ROBOTS:
        rs = [v for v in rows.values() if v["robot"] == r]
        by_robot[r] = {
            "base": float(np.mean([v["base"] for v in rs])),
            "online_adapted": float(np.mean([v["online_adapted"] for v in rs])),
            "n": len(rs),
        }
    by_scenario = {}
    for suite, short, scen in SCENARIOS:
        rs = [v for v in rows.values() if v["short"] == short]
        by_scenario[scen] = {
            "suite": suite,
            "base": float(np.mean([v["base"] for v in rs])),
            "online_adapted": float(np.mean([v["online_adapted"] for v in rs])),
            "n": len(rs),
        }
    summary = {
        "engine": "genesis_cpu",
        "sim_dt": 0.002,
        "probe_sim_dt": 0.001,
        "confirm_rule": "3 seeds x 20 ep = 60 confirm; >=5% success gain with >=3 net wins; or >=2cm error gain without success loss",
        "robots": ROBOTS,
        "scenarios": [{"suite": s, "short": sh, "scenario": n} for s, sh, n in SCENARIOS],
        "rows": rows,
        "by_robot": by_robot,
        "by_scenario": by_scenario,
        "mean": {
            "base": float(np.mean([v["base"] for v in rows.values()])),
            "online_adapted": float(np.mean([v["online_adapted"] for v in rows.values()])),
            "n": len(rows),
        },
    }
    out = LOGS / "cross_engine_matrix_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print("n rows:", len(rows), "mean:", summary["mean"])
    for r in ROBOTS:
        print(r, by_robot[r])
    for k, v in by_scenario.items():
        print(k, v)


if __name__ == "__main__":
    main()
