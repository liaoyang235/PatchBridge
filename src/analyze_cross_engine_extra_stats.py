#!/usr/bin/env python
"""Combine 60-episode canonical logs with extra 60-episode seeds (3/4/5) into
120-episode paired evaluations and bootstrap CIs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"


def _concat(*lists):
    out = []
    for lst in lists:
        if lst:
            out.extend(lst)
    return out


def _paired(a, b):
    ka = {(int(r["seed"]), int(r["episode"])): bool(r["success"]) for r in a}
    kb = {(int(r["seed"]), int(r["episode"])): bool(r["success"]) for r in b}
    keys = sorted(set(ka) & set(kb))
    return np.array([float(ka[k]) - float(kb[k]) for k in keys])


def _boot(vals, n=5000, seed=0):
    vals = np.asarray(vals, float)
    if vals.size == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, vals.size, size=(n, vals.size))
    m = vals[idx].mean(axis=1)
    return {"mean": float(vals.mean()), "ci95": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))],
            "n": int(vals.size), "mean_se": float(vals.std(ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0}


def main():
    out = {"notes": "120-episode paired evaluation (seeds 0/1/2 canonical + seeds 3/4/5 extra)."}
    # group/objects
    g = json.loads((LOGS / "cross_engine_group_shift_summary.json").read_text())
    rows = {}; deltas_t = []; deltas_b = []
    for name, row in g["scenarios"].items():
        suite = row["suite"]; short = "_".join(name.split("_")[:2])
        canon = json.loads((LOGS / f"cross_engine_{suite}_online_{short}.json").read_text())
        extra = json.loads((LOGS / f"cross_engine_extra_{suite}_{short}.json").read_text())
        base = _concat(canon["policies"]["base"]["results"], extra["policies"]["base"]["results"])
        online = _concat(canon["policies"]["online_adapted"]["results"], extra["policies"]["online_adapted"]["results"])
        transfer = _concat(
            json.loads((LOGS / f"cross_engine_transfer60_{suite}_{short}.json").read_text())["results"],
            extra["policies"].get("transfer", {}).get("results"),
        )
        d_ot = _paired(online, transfer)
        d_ob = _paired(online, base)
        deltas_t.append(d_ot); deltas_b.append(d_ob)
        rows[name] = {
            "suite": suite,
            "n_base": len(base), "n_online": len(online), "n_transfer": len(transfer),
            "base": float(np.mean([r["success"] for r in base])) if base else None,
            "transfer": float(np.mean([r["success"] for r in transfer])) if transfer else None,
            "online": float(np.mean([r["success"] for r in online])) if online else None,
            "online_minus_transfer": _boot(d_ot),
            "online_minus_base": _boot(d_ob),
        }
    out["group_objects"] = {"pooled_online_minus_transfer": _boot(np.concatenate(deltas_t)),
                            "pooled_online_minus_base": _boot(np.concatenate(deltas_b)),
                            "rows": rows}
    # robot assets
    robots = ["xarm7", "kinova_gen3", "kuka_iiwa_14", "flexiv_rizon4", "franka_fr3", "unitree_g1"]
    rrows = {}; rt = []; rb = []
    for r in robots:
        canon = json.loads((LOGS / f"cross_engine_genesis_online_robot_assets_{r}.json").read_text())
        extra = json.loads((LOGS / f"cross_engine_extra_robot_{r}.json").read_text())
        agent = json.loads((LOGS / f"cross_engine_genesis_agent_robot_assets_{r}.json").read_text())
        base = _concat(canon["policies"]["base"]["results"], extra["policies"]["base"]["results"])
        online = _concat(canon["policies"]["online_adapted"]["results"], extra["policies"]["online_adapted"]["results"])
        transfer = _concat(agent["policies"]["agent"]["results"], extra["policies"].get("transfer", {}).get("results"))
        d_ot = _paired(online, transfer); d_ob = _paired(online, base)
        rt.append(d_ot); rb.append(d_ob)
        rrows[r] = {"design": len(base), "base": float(np.mean([x["success"] for x in base])),
                    "transfer": float(np.mean([x["success"] for x in transfer])),
                    "online": float(np.mean([x["success"] for x in online])),
                    "online_minus_transfer": _boot(d_ot), "online_minus_base": _boot(d_ob)}
    out["robot_assets"] = {"pooled_online_minus_transfer": _boot(np.concatenate(rt)),
                           "pooled_online_minus_base": _boot(np.concatenate(rb)), "rows": rrows}
    # matrix
    m = json.loads((LOGS / "cross_engine_matrix_summary.json").read_text())
    mrows = {}; mb = []
    for key, row in m["rows"].items():
        robot = row["robot"]; short = row["short"]
        canon = json.loads((LOGS / f"cross_engine_matrix_{robot}_{short}.json").read_text())
        extra = json.loads((LOGS / f"cross_engine_extra_matrix_{robot}_{short}.json").read_text())
        base = _concat(canon["policies"]["base"]["results"], extra["policies"]["base"]["results"])
        online = _concat(canon["policies"]["online_adapted"]["results"], extra["policies"]["online_adapted"]["results"])
        d = _paired(online, base); mb.append(d)
        mrows[key] = {"base": float(np.mean([x["success"] for x in base])),
                      "online": float(np.mean([x["success"] for x in online])),
                      "online_minus_base": _boot(d)}
    out["matrix"] = {"pooled_online_minus_base": _boot(np.concatenate(mb)), "rows": mrows}
    (LOGS / "cross_engine_stats_120.json").write_text(json.dumps(out, indent=2))
    print("group online-transfer:", out["group_objects"]["pooled_online_minus_transfer"])
    print("group online-base:", out["group_objects"]["pooled_online_minus_base"])
    print("robot online-transfer:", out["robot_assets"]["pooled_online_minus_transfer"])
    print("robot online-base:", out["robot_assets"]["pooled_online_minus_base"])
    print("matrix online-base:", out["matrix"]["pooled_online_minus_base"])


if __name__ == "__main__":
    main()
