#!/usr/bin/env python
"""Paired bootstrap confidence intervals for cross-engine online vs transfer/base."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"


def pair_deltas(rows_a, rows_b):
    def key_map(rows):
        return {(int(r["seed"]), int(r["episode"])): bool(r["success"]) for r in rows}
    a, b = key_map(rows_a), key_map(rows_b)
    common = sorted(set(a) & set(b))
    if not common:
        return np.array([])
    return np.array([float(a[k]) - float(b[k]) for k in common])


def boot_mean_ci(vals, n_boot=5000, seed=0):
    vals = np.asarray(vals, dtype=float)
    if vals.size == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, vals.size, size=(n_boot, vals.size))
    means = vals[idx].mean(axis=1)
    return {
        "mean": float(vals.mean()),
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "n": int(vals.size),
        "mean_se": float(vals.std(ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0,
    }


def main():
    out = {"notes": "Paired per-episode success deltas; bootstrap 95% CI over paired episodes; canonical policy vs transfer/base."}
    # combo/objects online vs transfer
    g = json.loads((LOGS / "cross_engine_group_shift_summary.json").read_text())
    per_scen = {}
    all_deltas = []
    for name, row in g["scenarios"].items():
        suite = row["suite"]; short = "_".join(name.split("_")[:2])
        online = json.loads((LOGS / f"cross_engine_{suite}_online_{short}.json").read_text())
        transfer = json.loads((LOGS / f"cross_engine_transfer60_{suite}_{short}.json").read_text())
        d = pair_deltas(online["policies"]["online_adapted"]["results"], transfer["results"])
        per_scen[name] = boot_mean_ci(d)
        all_deltas.append(d)
    pooled = np.concatenate(all_deltas) if all_deltas else np.array([])
    out["group_objects_online_vs_transfer"] = {
        "pooled": boot_mean_ci(pooled),
        "per_scenario": per_scen,
    }
    # robot assets online vs transfer
    rcanon = json.loads((LOGS / "cross_engine_genesis_online_summary.json").read_text())
    per_robot = {}; all_r = []
    for robot in ["xarm7", "kinova_gen3", "kuka_iiwa_14", "flexiv_rizon4", "franka_fr3", "unitree_g1"]:
        online = json.loads((LOGS / f"cross_engine_genesis_online_robot_assets_{robot}.json").read_text())
        transfer = json.loads((LOGS / f"cross_engine_genesis_agent_robot_assets_{robot}.json").read_text())
        d = pair_deltas(online["policies"]["online_adapted"]["results"], transfer["policies"]["agent"]["results"])
        per_robot[robot] = boot_mean_ci(d)
        all_r.append(d)
    out["robot_assets_online_vs_transfer"] = {
        "pooled": boot_mean_ci(np.concatenate(all_r) if all_r else np.array([])),
        "per_robot": per_robot,
    }
    # matrix online vs base
    m = json.loads((LOGS / "cross_engine_matrix_summary.json").read_text())
    per_cell = {}; all_m = []
    for key, row in m["rows"].items():
        robot = row["robot"]; short = row["short"]
        f = LOGS / f"cross_engine_matrix_{robot}_{short}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        delta = pair_deltas(d["policies"]["online_adapted"]["results"], d["policies"]["base"]["results"])
        per_cell[key] = boot_mean_ci(delta)
        all_m.append(delta)
    out["matrix_online_vs_base"] = {
        "pooled": boot_mean_ci(np.concatenate(all_m) if all_m else np.array([])),
        "per_cell": per_cell,
    }
    (LOGS / "cross_engine_stats.json").write_text(json.dumps(out, indent=2))
    print("group pooled", out["group_objects_online_vs_transfer"]["pooled"])
    print("robot pooled", out["robot_assets_online_vs_transfer"]["pooled"])
    print("matrix pooled", out["matrix_online_vs_base"]["pooled"])


if __name__ == "__main__":
    main()
