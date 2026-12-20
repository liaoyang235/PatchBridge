#!/usr/bin/env python
"""Aggregate expanded slip-aware action controller evaluation results."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"


def _rows():
    out = {"group_objects": {}, "robot_assets": {}, "matrix": {}}
    g = json.loads((LOGS / "cross_engine_group_shift_summary.json").read_text())
    for name, row in g["scenarios"].items():
        suite = row["suite"]; short = "_".join(name.split("_")[:2])
        f = LOGS / f"cross_engine_action_ctrl_{suite}_{short}.json"
        if not f.exists(): continue
        d = json.loads(f.read_text())
        out["group_objects"][name] = {
            "suite": suite,
            "canonical": float(row["genesis_online_adapted"]),
            "action": float(d["official_success"]),
            "delta": float(d["official_success"] - row["genesis_online_adapted"]),
            "selected": d["selected_action"], "selected_config": d["selected_config"],
            "confirm_trials": d["confirm_trials"],
            "canonical_err": d["canonical_official_mean_err"],
            "action_err": d["official_mean_err"],
        }
    m = json.loads((LOGS / "cross_engine_matrix_summary.json").read_text())
    for key, row in m["rows"].items():
        robot = row["robot"]; short = row["short"]
        f = LOGS / f"cross_engine_action_ctrl_matrix_{robot}_{short}.json"
        if not f.exists(): continue
        d = json.loads(f.read_text())
        out["matrix"][key] = {
            "robot": robot, "short": short, "suite": row["suite"],
            "canonical": float(row["online_adapted"]),
            "action": float(d["official_success"]),
            "delta": float(d["official_success"] - row["online_adapted"]),
            "selected": d["selected_action"],
            "confirm_trials": d["confirm_trials"],
        }
    for r in ["xarm7", "kinova_gen3", "kuka_iiwa_14", "flexiv_rizon4", "franka_fr3", "unitree_g1"]:
        f = LOGS / f"cross_engine_action_ctrl_robot_{r}.json"
        rlog = LOGS / f"cross_engine_genesis_online_robot_assets_{r}.json"
        if not f.exists() or not rlog.exists(): continue
        d = json.loads(f.read_text())
        canon = json.loads(rlog.read_text())["policies"]["online_adapted"]["success_final_0.05"]
        out["robot_assets"][r] = {
            "canonical": float(canon), "action": float(d["official_success"]),
            "delta": float(d["official_success"] - canon),
            "selected": d["selected_action"], "confirm_trials": d["confirm_trials"],
        }
    return out


def main():
    rows = _rows()
    means = {}
    for k, rs in rows.items():
        if rs:
            means[k] = {
                "n": len(rs),
                "canonical": float(np.mean([v["canonical"] for v in rs.values()])),
                "action": float(np.mean([v["action"] for v in rs.values()])),
                "delta": float(np.mean([v["action"] for v in rs.values()])
                               - np.mean([v["canonical"] for v in rs.values()])),
            }
    out = {"means": means, "rows": rows}
    (LOGS / "cross_engine_action_ctrl_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(means, indent=2))
    for group, rs in rows.items():
        for k, v in rs.items():
            if abs(v["delta"]) > 1e-9 or v.get("selected", "none") != "none":
                print(f"{group} {k}: {v['canonical']:.3f}->{v['action']:.3f} sel={v.get('selected')}")


if __name__ == "__main__":
    main()
