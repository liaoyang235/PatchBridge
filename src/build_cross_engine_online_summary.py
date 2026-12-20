#!/usr/bin/env python
"""Aggregate strict-confirm cross-engine online adaptation + ablation logs.

Reads the per-scenario JSON files produced by cross_engine_genesis_online.py
and preserves the MuJoCo-transferred-Agent reference columns from the
pre-strict summary backup. Writes:
  logs/cross_engine_group_shift_summary.json
  logs/cross_engine_genesis_online_summary.json
  logs/cross_engine_ablation_summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
BACKUP = LOGS / "cross_engine_online_prestrict_backup_20261219"
ABLATIONS = ["obs_bias_only", "space_only", "analytic", "group_analytic", "online_adapted"]


def _pol(res):
    return {
        "success": float(res["success_final_0.05"]),
        "mean_err": float(res["mean_final_err"]),
    }


def _ablation_from_log(d):
    pols = d.get("policies", {})
    out = {"base": _pol(pols["base"])}
    for k in ABLATIONS:
        if k in pols:
            out[k] = _pol(pols[k])
    return out


def _mean_dict(rows, key):
    vals = [r[key] for r in rows if r is not None and key in r]
    return float(np.mean(vals)) if vals else None


def build_group_objects():
    old = json.loads((BACKUP / "cross_engine_group_shift_summary.json").read_text())
    scenarios = old["scenarios"]
    abl_rows = []
    for name, row in scenarios.items():
        suite = row["suite"]
        short = "_".join(name.split("_")[:2])
        f = LOGS / f"cross_engine_{suite}_online_{short}.json"
        d = json.loads(f.read_text())
        oc = d["online_calibration"]
        pols = d["policies"]
        tf = LOGS / f"cross_engine_transfer60_{suite}_{short}.json"
        if tf.exists():
            t = json.loads(tf.read_text())
            row["mujoco_transferred_agent"] = float(t["success_final_0.05"])
            row["transferred_mean_err"] = float(t["mean_final_err"])
            row["transferred_source"] = str(tf.relative_to(ROOT))
        row["episodes_per_seed"] = int(d.get("episodes", 20))
        row["base"] = float(pols["base"]["success_final_0.05"])
        row["base_mean_err"] = float(pols["base"]["mean_final_err"])
        row["genesis_online_adapted"] = float(pols["online_adapted"]["success_final_0.05"])
        row["online_mean_err"] = float(pols["online_adapted"]["mean_final_err"])
        row["online_accepted"] = bool(oc["accepted"])
        row["online_analytic_accepted"] = bool(oc.get("analytic_accepted", False))
        row["online_space_obs_accepted"] = bool(oc.get("space_obs_accepted", oc.get("analytic_accepted", False)))
        row["online_group_analytic_accepted"] = bool(oc.get("group_analytic_accepted", False))
        row["selected_initial_candidate"] = oc.get("selected_initial_candidate")
        row["online_search_accepted"] = any(
            t.get("accepted") for h in oc.get("search_history", []) for t in h.get("confirm_trials", [])
        )
        row["online_accept_reason"] = (
            "search" if row["online_search_accepted"] else
            ((oc.get("selected_initial_candidate") or "analytic") if row["online_accepted"] else "rejected")
        )
        row["theta_group_est"] = oc.get("theta_group_est")
        row["group_probe_info"] = oc.get("group_probe_info")
        row["final_source"] = oc.get("final_source")
        row["holdout_final_ok"] = (oc.get("holdout_validation") or {}).get("final_ok")
        row["holdout_final_source"] = (oc.get("holdout_validation") or {}).get("final_source")
        row["confirm_seeds"] = d.get("confirm_seeds")
        row["confirm_episodes_total"] = d.get("confirm_episodes_total")
        row["acceptance_rule"] = d.get("acceptance_rule") or oc.get("acceptance_rule")
        row["theta_space"] = oc.get("theta_space")
        row["obs_bias_est"] = oc.get("obs_bias_est")
        row["online_source"] = str(f.relative_to(ROOT))
        row["ablation"] = _ablation_from_log(d)
        abl_rows.append({"name": name, "suite": suite, **row["ablation"]})
    # recompute summary means
    def m(key):
        return [scenarios[k][key] for k in scenarios]
    old["mean"] = {
        "base": float(np.mean(m("base"))),
        "mujoco_transferred_agent": float(np.mean(m("mujoco_transferred_agent"))),
        "genesis_online_adapted": float(np.mean(m("genesis_online_adapted"))),
        "online_minus_transfer": float(np.mean(m("genesis_online_adapted")) - np.mean(m("mujoco_transferred_agent"))),
    }
    for suite in ("combo", "objects"):
        keys = [k for k in scenarios if scenarios[k]["suite"] == suite]
        old[f"{suite}_mean"] = {
            "base": float(np.mean([scenarios[k]["base"] for k in keys])),
            "mujoco_transferred_agent": float(np.mean([scenarios[k]["mujoco_transferred_agent"] for k in keys])),
            "genesis_online_adapted": float(np.mean([scenarios[k]["genesis_online_adapted"] for k in keys])),
        }
    # aggregate ablation statistics
    old["ablation_means"] = {}
    for key in ["base"] + ABLATIONS:
        rows_k = [scenarios[k]["ablation"][key] for k in scenarios if key in scenarios[k]["ablation"]]
        old["ablation_means"][key] = {
            "success": float(np.mean([r["success"] for r in rows_k])) if rows_k else None,
            "mean_err": float(np.mean([r["mean_err"] for r in rows_k])) if rows_k else None,
            "n": len(rows_k),
        }
    old["acceptance_rule"] = d.get("acceptance_rule") or old.get("acceptance_rule")
    old["episodes_per_seed"] = int(d.get("episodes", 20))
    if "src/eval_cross_engine_transfer60.py" not in old.get("source_scripts", []):
        old.setdefault("source_scripts", []).append("src/eval_cross_engine_transfer60.py")
    old["notes"] = ("Full combo (6) + objects (7) suites; group/object shifts and box/cylinder/sphere supported "
                    "(curved primitives use box tabletop collision). Strict pooled confirmation: 3 seeds x 20 "
                    "episodes = 60 confirmation episodes; accepts >=5% success gain with >=3 net wins and no >1cm "
                    "mean-error regression, or >=2cm error gain without success loss. Official evaluations use "
                    "20 episodes x seeds 0/1/2 = 60 episodes/scenario (base/transfer/online/ablation all matched).")
    (LOGS / "cross_engine_group_shift_summary.json").write_text(json.dumps(old, indent=2))
    return old, abl_rows


def build_robot_assets():
    old = json.loads((BACKUP / "cross_engine_genesis_online_summary.json").read_text())
    robots = old["robots"]
    robots.pop("panda_main01_nominal", None)
    abl_rows = []
    for robot, row in robots.items():
        f = LOGS / f"cross_engine_genesis_online_robot_assets_{robot}.json"
        d = json.loads(f.read_text())
        oc = d["online_calibration"]
        pols = d["policies"]
        row["episodes_per_seed"] = d["episodes"]
        row["seeds"] = d["seeds"]
        row["search_seeds"] = d["search_seeds"]
        row["confirm_seeds"] = d["confirm_seeds"]
        row["search_episodes"] = d["search_episodes"]
        row["confirm_episodes"] = d["confirm_episodes"]
        row["confirm_episodes_total"] = d.get("confirm_episodes_total")
        row["genesis_base_shifted"] = float(pols["base"]["success_final_0.05"])
        row["genesis_base_shifted_mean_err"] = float(pols["base"]["mean_final_err"])
        row["genesis_online_adapted"] = float(pols["online_adapted"]["success_final_0.05"])
        row["genesis_online_adapted_mean_err"] = float(pols["online_adapted"]["mean_final_err"])
        row["accepted"] = bool(oc["accepted"])
        row["policy_source"] = pols["online_adapted"].get("policy_source")
        row["search_rounds"] = len(oc.get("search_history", []))
        row["search_accepted"] = any(
            t.get("accepted") for h in oc.get("search_history", []) for t in h.get("confirm_trials", [])
        )
        row["theta_space"] = oc.get("theta_space")
        row["obs_bias_est"] = oc.get("obs_bias_est")
        row["encoder_offset_correction"] = oc.get("encoder_offset_correction")
        row["verify_base"] = oc.get("verify_base")
        row["verify_patched"] = oc.get("verify_patched")
        row["acceptance_rule"] = d.get("acceptance_rule") or oc.get("acceptance_rule")
        row["source_file"] = str(f.relative_to(ROOT))
        row["ablation"] = _ablation_from_log(d)
        abl_rows.append({"name": robot, "suite": "robot_assets", **row["ablation"]})
    # main Panda nominal
    fp = LOGS / "cross_engine_genesis_online_main_panda.json"
    if fp.exists():
        d = json.loads(fp.read_text())
        oc = d["online_calibration"]
        pols = d["policies"]
        old["panda_main01_nominal"] = {
            "genesis_base_nominal": float(pols["base"]["success_final_0.05"]),
            "genesis_base_mean_err": float(pols["base"]["mean_final_err"]),
            "genesis_online_adapted": float(pols["online_adapted"]["success_final_0.05"]),
            "genesis_online_adapted_mean_err": float(pols["online_adapted"]["mean_final_err"]),
            "accepted": bool(oc["accepted"]),
            "analytic_accepted": bool(oc.get("analytic_accepted", False)),
            "search_accepted": any(
                t.get("accepted") for h in oc.get("search_history", []) for t in h.get("confirm_trials", [])
            ),
            "acceptance_rule": d.get("acceptance_rule") or oc.get("acceptance_rule"),
            "ablation": _ablation_from_log(d),
            "source_file": str(fp.relative_to(ROOT)),
        }
        abl_rows.append({"name": "panda_main01_nominal", "suite": "main", **old["panda_main01_nominal"]["ablation"]})
    # recompute robot-assets means; preserve transferred reference from old
    ref_transfer = old["robot_assets_mean"]["mujoco_transferred_agent"]
    old["robot_assets_mean"] = {
        "genesis_base_shifted": float(np.mean([r["genesis_base_shifted"] for r in robots.values()])),
        "genesis_online_adapted": float(np.mean([r["genesis_online_adapted"] for r in robots.values()])),
        "mujoco_transferred_agent": ref_transfer,
        "online_minus_transfer": float(np.mean([r["genesis_online_adapted"] for r in robots.values()]) - ref_transfer),
    }
    old["ablation_means"] = {}
    for key in ["base"] + ABLATIONS:
        rows_k = [r["ablation"][key] for r in robots.values() if key in r["ablation"]]
        old["ablation_means"][key] = {
            "success": float(np.mean([x["success"] for x in rows_k])) if rows_k else None,
            "mean_err": float(np.mean([x["mean_err"] for x in rows_k])) if rows_k else None,
            "n": len(rows_k),
        }
    (LOGS / "cross_engine_genesis_online_summary.json").write_text(json.dumps(old, indent=2))
    return old, abl_rows


def main():
    group, g_abl = build_group_objects()
    robots, r_abl = build_robot_assets()
    abl = {
        "engine": "genesis_cpu",
        "variants": ["base", "obs_bias_only", "space_only", "analytic", "online_adapted"],
        "notes": ("Component ablation on the official split (seeds 0/1/2, 10 eps/seed = 30 eps/scenario). "
                  "obs_bias_only = canonical observation-bias patch only; space_only = theta_space kp patch + "
                  "encoder zero-offset correction; analytic = both; online_adapted = final verified/accepted policy."),
        "group_objects": {
            "mean": group["ablation_means"],
            "rows": g_abl,
        },
        "robot_assets": {
            "mean": robots["ablation_means"],
            "rows": r_abl,
        },
        "panda_main01_nominal": robots.get("panda_main01_nominal"),
    }
    (LOGS / "cross_engine_ablation_summary.json").write_text(json.dumps(abl, indent=2))
    print("group mean:", group["mean"])
    print("group ablation:", group["ablation_means"])
    print("robot assets mean:", robots["robot_assets_mean"])
    print("robot ablation:", robots["ablation_means"])


if __name__ == "__main__":
    main()
