#!/usr/bin/env python
"""Aggregate unified action-layer adaptation results on canonical online policies."""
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
        f = LOGS / f"cross_engine_action_{suite}_{short}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        rows[name] = {
            "suite": suite,
            "canonical_success": d["canonical_official_success"],
            "action_success": d["official_success"],
            "delta": float(d["official_success"] - d["canonical_official_success"]),
            "canonical_mean_err": d["canonical_official_mean_err"],
            "action_mean_err": d["official_mean_err"],
            "selected_action": d["selected_action"],
            "selected_config": d["selected_config"],
            "confirm_trials": d["confirm_trials"],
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
                "canonical_success": float(np.mean([rows[k]["canonical_success"] for k in keys])),
                "action_success": float(np.mean([rows[k]["action_success"] for k in keys])),
                "delta": float(np.mean([rows[k]["action_success"] for k in keys])
                               - np.mean([rows[k]["canonical_success"] for k in keys])),
                "canonical_mean_err": float(np.mean([rows[k]["canonical_mean_err"] for k in keys])),
                "action_mean_err": float(np.mean([rows[k]["action_mean_err"] for k in keys])),
            }
    out = {"notes": "Action-layer candidates evaluated on canonical online policy; search->confirm strict->official 60 episodes.", "means": means, "rows": rows}
    (LOGS / "cross_engine_action_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(means, indent=2))
    for k, v in rows.items():
        print(f"{k[:35]:35} {v['canonical_success']:.3f}->{v['action_success']:.3f} sel={v['selected_action']}")


if __name__ == "__main__":
    main()
