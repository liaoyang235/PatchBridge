#!/usr/bin/env python
"""Reconstruct saved adapted policies from online JSON logs and write them to
unique artifact paths (robot__scenario.pt for --force-robot matrix runs).

Uses the logged theta_space, obs_bias_est, encoder corrections and accepted
search candidate ops to replay the analytic+search patch sequence exactly.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cross_engine_genesis_online import (
    GROUP_NOMINAL_FEATURES,
    apply_candidate_ops,
)
from patch_compiler import apply_obs_bias_correction, compile_group_patch, compile_space_patch
from policy_model import load_policy, save_policy


def reconstruct(d):
    oc = d["online_calibration"]
    base_path = d.get("base_policy") or "logs/exported_policy/base_20m/policy.pt"
    bp = Path(base_path)
    if not bp.is_absolute():
        bp = ROOT / bp
    base_policy = load_policy(bp)
    theta = dict(oc["theta_space"])
    theta["zero_offset"] = [0.0] * 7
    space_policy, edits = compile_space_patch(base_policy, theta)
    raw = np.zeros(66, dtype=np.float64)
    bias = np.asarray(oc.get("obs_bias_est", [0.0, 0.0, 0.0]), dtype=np.float64)
    raw[9:12] += bias
    raw[46:49] += bias
    raw[49:52] -= bias
    analytic_policy = copy.deepcopy(space_policy)
    apply_obs_bias_correction(analytic_policy, raw, label="observation_box_pose_correction")
    cur = copy.deepcopy(analytic_policy)
    if (oc.get("selected_initial_candidate") == "space_obs_group"
            and oc.get("theta_group_est") is not None):
        cur, _ = compile_group_patch(
            cur, oc["theta_group_est"], nominal=GROUP_NOMINAL_FEATURES
        )
    final_source = oc.get("final_source") or (
        "final" if oc.get("accepted") else "base_rejected"
    )
    if final_source == "final":
        for h in oc.get("search_history", []):
            for t in h.get("confirm_trials", []):
                if t.get("accepted"):
                    cur, _ = apply_candidate_ops(cur, t["ops"])
                    break
    final_policy = cur if oc.get("accepted") else base_policy
    return final_policy, bp


def state_diff(a, b):
    sa = a.state_dict() if hasattr(a, "state_dict") else a
    sb = b.state_dict() if hasattr(b, "state_dict") else b
    return max(float((sa[k].float() - sb[k].float()).abs().max()) for k in sa.keys()
               if k in sb and sa[k].shape == sb[k].shape and sa[k].is_floating_point())


def collect_logs():
    files = []
    group = ROOT / "logs" / "cross_engine_group_shift_summary.json"
    if group.exists():
        for name, row in json.loads(group.read_text())["scenarios"].items():
            suite = row["suite"]
            short = "_".join(name.split("_")[:2])
            files.append(ROOT / "logs" / f"cross_engine_{suite}_online_{short}.json")
    for r in ["xarm7", "kinova_gen3", "kuka_iiwa_14", "flexiv_rizon4", "franka_fr3", "unitree_g1"]:
        files.append(ROOT / "logs" / f"cross_engine_genesis_online_robot_assets_{r}.json")
    files.append(ROOT / "logs" / "cross_engine_genesis_online_main_panda.json")
    files.extend(sorted((ROOT / "logs").glob("cross_engine_matrix_*.json")))
    out = []
    for f in files:
        if not f.exists() or f.name.endswith("_summary.json"):
            continue
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if "online_calibration" in d:
            out.append(f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    checked = 0
    mismatches = []
    written = 0
    for f in collect_logs():
        d = json.loads(f.read_text())
        policy, base_path = reconstruct(d)
        suite = d["suite"]
        scen = d["scenario"]
        robot = d["robot"]
        force = d.get("force_robot")
        stem = f"{robot}__{scen}" if force else scen
        out_path = ROOT / "logs" / "cross_engine_online_policies" / suite / f"{stem}.pt"
        if out_path.exists():
            old = load_policy(out_path)
            diff = state_diff(policy, old)
            checked += 1
            if diff > 1e-5:
                mismatches.append((str(f), str(out_path), diff))
        if not args.check_only:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            save_policy(policy, out_path, extra={
                "suite": suite,
                "scenario": scen,
                "robot": robot,
                "accepted": bool(d["online_calibration"].get("accepted")),
                "encoder_offset_correction": (
                    d["online_calibration"].get("encoder_offset_correction")
                    if d["online_calibration"].get("accepted") else None
                ),
                "source_script": "reconstruct_cross_engine_policies.py",
                "source_log": str(f.relative_to(ROOT)),
            })
            written += 1
    print(f"checked={checked} mismatches={len(mismatches)} written={written}")
    for m in mismatches[:10]:
        print("MISMATCH", m)


if __name__ == "__main__":
    main()
