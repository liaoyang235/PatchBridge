#!/usr/bin/env python
"""End-to-end Phase B/C pipeline: probe -> estimate -> compile patch -> evaluate -> library.

Runs:
  1. theta_space calibration experiments (zero offset, kp, delay)
  2. theta_group calibration experiments (nominal + 3 object groups)
  3. two-level combined calibration (space shift + heavy group)
  4. patch library add / reuse-before-verify / negative-transfer rejection
     / novel-group rejection / space invalidation

Usage:
  python src/calibration_pipeline.py --episodes 30 --seed 0 \
      --out logs/calibration_experiment.json --library logs/patch_library
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from estimators import estimate_group, estimate_space
from patch_compiler import (
    compile_group_patch,
    compile_space_patch,
    run_consistency_check,
)
from patch_library import PatchLibrary
from perturb import PRESET_GROUPS, GroupShift, ShiftedEnv, SpaceShift
from policy_model import load_policy
from probes import (
    probe_group_grasp_lift,
    probe_press,
    probe_push,
    probe_space,
)
from shift_baseline import evaluate_scenario, sample_episodes

SPACE_ID = "lab_A"
BOX_PROBE_POS = np.array([0.55, 0.0, 0.03])


def run_group_probes(
    space: SpaceShift,
    group: GroupShift,
    sensor_noise: float = 0.0,
    seed: int = 0,
):
    env = ShiftedEnv(space=space, group=group)
    grasp = probe_group_grasp_lift(env, box_pos=BOX_PROBE_POS, sensor_noise_scale=sensor_noise, seed=seed)
    env = ShiftedEnv(space=space, group=group)
    press = probe_press(env, box_pos=BOX_PROBE_POS, sensor_noise_scale=sensor_noise, seed=seed)
    env = ShiftedEnv(space=space, group=group)
    push = probe_push(env, box_pos=BOX_PROBE_POS, sensor_noise_scale=sensor_noise, seed=seed)
    return grasp, press, push


def evaluate_policy(policy, episodes, space: SpaceShift, group: GroupShift):
    summary, _ = evaluate_scenario(policy, episodes, space, group)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="logs/exported_policy/base_20m/policy.pt")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sensor_noise", type=float, default=0.0)
    ap.add_argument("--out", default="logs/calibration_experiment.json")
    ap.add_argument("--library", default="logs/patch_library")
    ap.add_argument("--reuse_threshold", type=float, default=1.2)
    args = ap.parse_args()

    t_start = time.time()
    base_policy = load_policy(args.policy)
    tmp_env = ShiftedEnv()
    episodes = sample_episodes(tmp_env, args.episodes, args.seed)

    # fresh library
    lib_root = Path(args.library)
    if lib_root.exists():
        shutil.rmtree(lib_root)
    library = PatchLibrary(lib_root)

    results: Dict[str, Any] = {
        "policy": str(Path(args.policy).resolve()),
        "episodes": args.episodes,
        "seed": args.seed,
        "sensor_noise": args.sensor_noise,
        "space_experiments": [],
        "group_experiments": [],
        "library": {},
    }

    # ------------------------------------------------------------------
    # 1. Space calibration experiments
    # ------------------------------------------------------------------
    print("=== 1. theta_space calibration ===")
    space_scenarios = [
        ("zero_offset_0.05", SpaceShift(name="zero_offset_0.05", zero_offset=(0.05, -0.05, 0.04, -0.04, 0.03, -0.03, 0.025))),
        ("zero_offset_0.02", SpaceShift(name="zero_offset_0.02", zero_offset=(0.02, -0.02, 0.015, -0.015, 0.01, -0.01, 0.01))),
        ("kp_x0.5", SpaceShift(name="kp_x0.5", actuator_kp_scale=0.5)),
        ("delay_2", SpaceShift(name="delay_2", action_delay_steps=2)),
    ]
    nominal_group = GroupShift(name="nominal")
    space_estimates: Dict[str, Dict[str, Any]] = {}
    for name, shift in space_scenarios:
        env = ShiftedEnv(space=shift, group=nominal_group)
        trace = probe_space(env, sensor_noise_scale=args.sensor_noise, seed=args.seed)
        est = estimate_space(trace)
        space_estimates[name] = est
        patched, edits = compile_space_patch(base_policy, est)
        chk = run_consistency_check(base_policy, patched, est)
        base_sum = evaluate_policy(base_policy, episodes, shift, nominal_group)
        patch_sum = evaluate_policy(patched, episodes, shift, nominal_group)
        rec = {
            "name": name,
            "shift": shift.to_dict(),
            "theta_space_est": est,
            "edits": [e.to_dict() for e in edits],
            "consistency_check": chk,
            "base": base_sum,
            "patched": patch_sum,
        }
        results["space_experiments"].append(rec)
        print(
            f"  {name:<18} base succ={base_sum['success_final_0.05']:.3f} "
            f"patched succ={patch_sum['success_final_0.05']:.3f} "
            f"reward {base_sum['mean_reward']:.0f}->{patch_sum['mean_reward']:.0f} "
            f"delay_est={est['action_delay_steps']} kp_scale~{np.mean(est['kp_scale']):.2f} "
            f"off_rms={np.sqrt(np.mean(np.square(est['zero_offset']))):.3f}"
        )

    # Also calibrate space baseline (nominal) and store a space patch entry.
    env = ShiftedEnv(space=SpaceShift(name="nominal"), group=nominal_group)
    nominal_space_trace = probe_space(env, sensor_noise_scale=args.sensor_noise, seed=args.seed)
    nominal_space_est = estimate_space(nominal_space_trace)
    nominal_space_patch, _ = compile_space_patch(base_policy, nominal_space_est)
    library.add_entry(
        space_id=SPACE_ID,
        group_id="space_nominal",
        base_policy=str(args.policy),
        patched_policy=nominal_space_patch,
        patch_kind="space",
        theta_space=nominal_space_est,
        features={
            "zero_offset_rms": float(np.sqrt(np.mean(np.square(nominal_space_est["zero_offset"])))),
            "kp_scale_mean": float(np.mean(nominal_space_est["kp_scale"])),
            "action_delay_steps": float(nominal_space_est["action_delay_steps"]),
        },
        notes="space calibration baseline",
    )

    # ------------------------------------------------------------------
    # 2. Group calibration experiments
    # ------------------------------------------------------------------
    print("=== 2. theta_group calibration ===")
    nominal_features: Dict[str, Any] = {}
    group_patches: Dict[str, Any] = {}
    for gidx, gname in enumerate(["nominal", "light_slippery", "heavy_rough", "compliant"]):
        group = PRESET_GROUPS[gname]
        space_nom = SpaceShift(name="space_nominal")
        grasp, press, push = run_group_probes(
            space_nom, group, sensor_noise=args.sensor_noise, seed=args.seed
        )
        est = estimate_group(grasp, press, push, space_est=nominal_space_est)
        if gname == "nominal":
            nominal_features = {
                "mass_kg": est["mass_kg"],
                "friction_ratio": est["friction_ratio"],
                "stiffness_N_per_m": est["stiffness_N_per_m"],
                "slip_ratio": est["slip_ratio"],
            }
        patched, edits = compile_group_patch(base_policy, est, nominal=nominal_features or None)
        base_sum = evaluate_policy(base_policy, episodes, space_nom, group)
        patch_sum = evaluate_policy(patched, episodes, space_nom, group)
        entry = library.add_entry(
            space_id=SPACE_ID,
            group_id=gname,
            base_policy=str(args.policy),
            patched_policy=patched,
            patch_kind="group",
            theta_space=nominal_space_est,
            theta_group=est,
            features=est,
            edits=[e.to_dict() for e in edits],
            success_stats={
                "trials": args.episodes,
                "success": int(round(patch_sum["success_final_0.05"] * args.episodes)),
            },
            notes=f"group calibration for {gname}",
        )
        group_patches[gname] = patched
        rec = {
            "name": gname,
            "group_shift": group.to_dict(),
            "theta_group_est": est,
            "edits": [e.to_dict() for e in edits],
            "entry_id": entry["entry_id"],
            "base": base_sum,
            "patched": patch_sum,
        }
        results["group_experiments"].append(rec)
        print(
            f"  {gname:<16} base succ={base_sum['success_final_0.05']:.3f} "
            f"patched succ={patch_sum['success_final_0.05']:.3f} "
            f"reward {base_sum['mean_reward']:.0f}->{patch_sum['mean_reward']:.0f} "
            f"mass={est['mass_kg'] and round(est['mass_kg'], 3)} "
            f"fric={est['friction_ratio'] and round(est['friction_ratio'], 2)} "
            f"stiff={est['stiffness_N_per_m'] and round(est['stiffness_N_per_m'])} "
            f"slip={est['slip_ratio']:.2f}"
        )

    # ------------------------------------------------------------------
    # 3. Two-level combined calibration (space shift + group shift)
    # ------------------------------------------------------------------
    print("=== 3. two-level combined calibration ===")
    combo_space = SpaceShift(
        name="zero_offset_0.05",
        zero_offset=(0.05, -0.05, 0.04, -0.04, 0.03, -0.03, 0.025),
    )
    combo_group = PRESET_GROUPS["heavy_rough"]
    env = ShiftedEnv(space=combo_space, group=nominal_group)
    sp_trace = probe_space(env, sensor_noise_scale=args.sensor_noise, seed=args.seed)
    est_space_combo = estimate_space(sp_trace)
    grasp, press, push = run_group_probes(
        combo_space, combo_group, sensor_noise=args.sensor_noise, seed=args.seed
    )
    est_group_combo = estimate_group(
        grasp, press, push, space_est=est_space_combo
    )
    mid_policy, edits_space = compile_space_patch(base_policy, est_space_combo)
    final_policy, edits_group = compile_group_patch(
        mid_policy, est_group_combo, nominal=nominal_features
    )
    base_sum = evaluate_policy(base_policy, episodes, combo_space, combo_group)
    space_only_sum = evaluate_policy(mid_policy, episodes, combo_space, combo_group)
    final_sum = evaluate_policy(final_policy, episodes, combo_space, combo_group)
    combo_rec = {
        "name": "zero_offset_0.05+heavy_rough",
        "space_shift": combo_space.to_dict(),
        "group_shift": combo_group.to_dict(),
        "theta_space_est": est_space_combo,
        "theta_group_est": est_group_combo,
        "edits_space": [e.to_dict() for e in edits_space],
        "edits_group": [e.to_dict() for e in edits_group],
        "base": base_sum,
        "space_only": space_only_sum,
        "patched": final_sum,
    }
    results["combined_experiment"] = combo_rec
    print(
        f"  combo base={base_sum['success_final_0.05']:.3f} "
        f"space_only={space_only_sum['success_final_0.05']:.3f} "
        f"final={final_sum['success_final_0.05']:.3f}"
    )

    # store combined final patch under heavy_rough entry? add as separate entry
    combo_entry = library.add_entry(
        space_id=SPACE_ID,
        group_id="heavy_rough",
        base_policy=str(args.policy),
        patched_policy=final_policy,
        patch_kind="group_full",
        theta_space=est_space_combo,
        theta_group=est_group_combo,
        features=est_group_combo,
        edits=[e.to_dict() for e in edits_space] + [e.to_dict() for e in edits_group],
        success_stats={
            "trials": args.episodes,
            "success": int(round(final_sum["success_final_0.05"] * args.episodes)),
        },
        notes="combined space+group calibration for heavy_rough",
    )
    combo_rec["entry_id"] = combo_entry["entry_id"]

    # ------------------------------------------------------------------
    # 4. Patch library: reuse-before-verify and negative transfer rejection
    # ------------------------------------------------------------------
    print("=== 4. library lookup / reuse-before-verify ===")
    reuse_results = []
    # slightly perturbed new instances of each group
    instance_variants = {
        "light_slippery": GroupShift(name="light_slippery_inst2", mass_scale=0.52, friction_scale=0.49),
        "heavy_rough": GroupShift(name="heavy_rough_inst2", mass_scale=5.15, friction_scale=1.47),
        "compliant": GroupShift(name="compliant_inst2", mass_scale=2.06, solref_scale=7.8, com_offset=(0.0042, 0.0, 0.004), friction_scale=0.82),
    }
    for gname, inst_group in instance_variants.items():
        space_nom = SpaceShift(name="space_nominal")
        grasp, press, push = run_group_probes(
            space_nom, inst_group, sensor_noise=args.sensor_noise, seed=args.seed + 7
        )
        feats = estimate_group(grasp, press, push, space_est=nominal_space_est)
        nearest = library.nearest(feats, SPACE_ID, patch_kind="group")
        # verify-before-reuse against nearest entry
        verify = None
        reused_policy = None
        reused_sum = None
        base_sum = evaluate_policy(base_policy, episodes, space_nom, inst_group)
        if nearest is not None:
            verify = library.verify_before_reuse(
                nearest["entry"], feats, threshold=args.reuse_threshold
            )
            if verify["ok"]:
                reused_policy = library.load_entry_policy(nearest["entry"])
                reused_sum = evaluate_policy(reused_policy, episodes, space_nom, inst_group)
                library.record_result(
                    nearest["entry_id"],
                    trials=args.episodes,
                    successes=int(round(reused_sum["success_final_0.05"] * args.episodes)),
                )
        dist_to_all = []
        for e in library.find_candidates(SPACE_ID, patch_kind="group"):
            d, ns, _ = library._distance(feats, e)
            dist_to_all.append({"group_id": e["group_id"], "entry_id": e["entry_id"], "distance": d})
        dist_to_all.sort(key=lambda x: x["distance"])
        rec = {
            "group": gname,
            "instance_shift": inst_group.to_dict(),
            "features": feats,
            "nearest": None if nearest is None else {
                "entry_id": nearest["entry_id"],
                "group_id": nearest["group_id"],
                "distance": nearest["distance"],
            },
            "distances": dist_to_all,
            "verify": verify,
            "base": base_sum,
            "reused": reused_sum,
        }
        reuse_results.append(rec)
        print(
            f"  {gname:<16} nearest={nearest['group_id'] if nearest else None} "
            f"dist={nearest['distance']:.2f} verify_ok={verify['ok'] if verify else None} "
            f"base={base_sum['success_final_0.05']:.2f} "
            f"reused={reused_sum['success_final_0.05'] if reused_sum else None}"
        )

    # negative transfer rejection: novel object far from all groups
    novel_group = GroupShift(name="novel_mid_mass", mass_scale=3.5, friction_scale=1.0)
    space_nom = SpaceShift(name="space_nominal")
    grasp, press, push = run_group_probes(
        space_nom, novel_group, sensor_noise=args.sensor_noise, seed=args.seed + 11
    )
    novel_feats = estimate_group(grasp, press, push, space_est=nominal_space_est)
    novel_nearest = library.nearest(novel_feats, SPACE_ID, patch_kind="group")
    novel_verify = (
        library.verify_before_reuse(novel_nearest["entry"], novel_feats, threshold=args.reuse_threshold)
        if novel_nearest
        else None
    )
    novel_dists = []
    for e in library.find_candidates(SPACE_ID, patch_kind="group"):
        d, _, _ = library._distance(novel_feats, e)
        novel_dists.append({"group_id": e["group_id"], "entry_id": e["entry_id"], "distance": d})
    novel_dists.sort(key=lambda x: x["distance"])
    results["library"] = {
        "reuse_threshold": args.reuse_threshold,
        "reuse_instances": reuse_results,
        "novel_group": {
            "group_shift": novel_group.to_dict(),
            "features": novel_feats,
            "nearest": None if novel_nearest is None else {
                "entry_id": novel_nearest["entry_id"],
                "group_id": novel_nearest["group_id"],
                "distance": novel_nearest["distance"],
            },
            "distances": novel_dists,
            "verify": novel_verify,
            "rejected": bool(novel_verify is not None and not novel_verify["ok"]),
        },
        "entries_before_invalidation": library.summary(),
    }
    print(
        f"  novel_mid_mass   nearest={novel_nearest['group_id'] if novel_nearest else None} "
        f"dist={novel_nearest['distance']:.2f} verify_ok={novel_verify['ok'] if novel_verify else None} "
        f"rejected={results['library']['novel_group']['rejected']}"
    )

    # space invalidation demo (e.g., camera/robot maintenance)
    invalidated = library.invalidate_space(SPACE_ID, reason="demo: workspace re-configured")
    results["library"]["invalidated_entries"] = invalidated
    results["library"]["entries_after_invalidation"] = library.summary()
    print(f"  invalidate_space({SPACE_ID}) -> {invalidated} entries invalidated")

    results["elapsed_sec"] = time.time() - t_start
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
