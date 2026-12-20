#!/usr/bin/env python
"""Aggregate theta_group-conditioned adaptive group-candidate + holdout runs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"


def main():
    canon = json.loads((LOGS / "cross_engine_group_shift_summary.json").read_text())
    rows = {}
    for name, c in canon["scenarios"].items():
        suite = c["suite"]
        short = "_".join(name.split("_")[:2])
        f = LOGS / f"cross_engine_adapt_{suite}_{short}.json"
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
        rows[name] = {
            "suite": suite,
            "canonical_base": c["base"],
            "canonical_transfer": c["mujoco_transferred_agent"],
            "canonical_online": c["genesis_online_adapted"],
            "base": float(pols["base"]["success_final_0.05"]),
            "online": float(pols["online_adapted"]["success_final_0.05"]),
            "mean_err": float(pols["online_adapted"]["mean_final_err"]),
            "accepted": bool(oc.get("accepted")),
            "analytic_accepted": bool(oc.get("analytic_accepted")),
            "search_accepted": any(accepted_names),
            "accepted_candidates": accepted_names,
            "final_source": oc.get("final_source"),
            "holdout_final_ok": (oc.get("holdout_validation") or {}).get("final_ok"),
            "adaptive_candidates": (oc.get("group_probe_info") or {}).get("adaptive_candidate_names"),
            "theta_group_est": oc.get("theta_group_est"),
            "source_file": str(f.relative_to(ROOT)),
        }
    means = {}
    for group, keys in [
        ("all", list(rows)),
        ("combo", [k for k in rows if rows[k]["suite"] == "combo"]),
        ("objects", [k for k in rows if rows[k]["suite"] == "objects"]),
    ]:
        if keys:
            means[group] = {
                "n": len(keys),
                "base": float(np.mean([rows[k]["base"] for k in keys])),
                "transfer": float(np.mean([rows[k]["canonical_transfer"] for k in keys])),
                "canonical_online": float(np.mean([rows[k]["canonical_online"] for k in keys])),
                "adaptive_online": float(np.mean([rows[k]["online"] for k in keys])),
                "delta_vs_canonical_online": float(
                    np.mean([rows[k]["online"] for k in keys])
                    - np.mean([rows[k]["canonical_online"] for k in keys])
                ),
            }
    # matrix
    mcanon = json.loads((LOGS / "cross_engine_matrix_summary.json").read_text())
    mrows = {}
    for key, c in mcanon["rows"].items():
        robot = c["robot"]; short = c["short"]
        f = LOGS / f"cross_engine_matrix_adapt_{robot}_{short}.json"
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
        mrows[key] = {
            "robot": robot,
            "short": short,
            "canonical_base": c["base"],
            "canonical_online": c["online_adapted"],
            "online": float(pols["online_adapted"]["success_final_0.05"]),
            "accepted": bool(oc.get("accepted")),
            "accepted_candidates": accepted_names,
            "final_source": oc.get("final_source"),
            "adaptive_candidates": (oc.get("group_probe_info") or {}).get("adaptive_candidate_names"),
            "source_file": str(f.relative_to(ROOT)),
        }
    mmean = {}
    if mrows:
        mmean = {
            "n": len(mrows),
            "base": float(np.mean([v["canonical_base"] for v in mrows.values()])),
            "canonical_online": float(np.mean([v["canonical_online"] for v in mrows.values()])),
            "adaptive_online": float(np.mean([v["online"] for v in mrows.values()])),
            "delta_vs_canonical_online": float(
                np.mean([v["online"] for v in mrows.values()])
                - np.mean([v["canonical_online"] for v in mrows.values()])
            ),
        }
    out = {
        "notes": "theta_group-conditioned adaptive group candidates; group probes + strict confirm; 60-episode holdout applied to 13 combo/object runs; matrix adaptive group only.",
        "group_objects": {"means": means, "rows": rows},
        "matrix": {"mean": mmean, "rows": mrows},
    }
    (LOGS / "cross_engine_adaptive_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({"means": means, "matrix_mean": mmean}, indent=2))
    for k, v in rows.items():
        if abs(v["online"] - v["canonical_online"]) > 1e-9:
            print(f"CHANGED {k}: {v['canonical_online']:.3f} -> {v['online']:.3f} src={v['final_source']} cands={v['accepted_candidates']}")
    for k, v in mrows.items():
        if abs(v["online"] - v["canonical_online"]) > 1e-9:
            print(f"CHANGED_M {k}: {v['canonical_online']:.3f} -> {v['online']:.3f} src={v['final_source']} cands={v['accepted_candidates']}")


if __name__ == "__main__":
    main()
