#!/usr/bin/env python
"""Evaluate unified action-layer adaptation on top of a canonical adapted policy."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from action_adaptation import ACTION_CANDIDATES, ActionLayer
from cross_engine_genesis import GenesisPickCubeEnv
from cross_engine_genesis_agent import evaluate_policy_genesis, resolve_scenario
from cross_engine_genesis_online import _accept_candidate, _result_score
from policy_model import load_policy
from robot_envs.profiles import get_profile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="group", choices=["group", "robot", "matrix"])
    ap.add_argument("--suite", default="combo", choices=["combo", "objects", "robot_assets"])
    ap.add_argument("--robot", default="panda")
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--short", default=None)
    ap.add_argument("--search-seeds", default="1000,1001,1002")
    ap.add_argument("--search-episodes", type=int, default=8)
    ap.add_argument("--confirm-seeds", default="2000,2001,2002")
    ap.add_argument("--confirm-episodes", type=int, default=20)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--candidate-names", default=None,
                    help="optional comma-separated subset of ACTION_CANDIDATES")
    args = ap.parse_args()

    if args.mode == "group":
        sc = resolve_scenario(args.suite, "panda", args.scenario)
        robot = getattr(sc, "robot_id", None) or "panda"
        short = args.short or "_".join(sc.name.split("_")[:2])
        canon_path = ROOT / "logs" / f"cross_engine_{args.suite}_online_{short}.json"
        pol_path = ROOT / "logs" / "cross_engine_online_policies" / args.suite / f"{sc.name}.pt"
    elif args.mode == "robot":
        sc = resolve_scenario("robot_assets", args.robot, None)
        robot = args.robot
        short = robot
        canon_path = ROOT / "logs" / f"cross_engine_genesis_online_robot_assets_{robot}.json"
        pol_path = ROOT / "logs" / "cross_engine_online_policies" / "robot_assets" / f"{sc.name}.pt"
    else:
        sc = resolve_scenario(args.suite, args.robot, args.scenario)
        robot = args.robot
        short = args.short or "_".join(sc.name.split("_")[:2])
        canon_path = ROOT / "logs" / f"cross_engine_matrix_{robot}_{short}.json"
        pol_path = (ROOT / "logs" / "cross_engine_online_policies" / args.suite
                    / f"{robot}__{sc.name}.pt")
    profile = get_profile(robot)
    canon = json.loads(canon_path.read_text())
    oc = canon["online_calibration"]
    accepted = bool(oc.get("accepted"))
    corr = oc.get("encoder_offset_correction") if accepted else None
    policy = load_policy(pol_path)
    env = GenesisPickCubeEnv(
        robot_profile=robot, xml_path=profile.xml_path,
        space_shift=getattr(sc, "space_shift", None),
        group_shift=getattr(sc, "group_shift", None),
        object_spec=getattr(sc, "object_spec", None),
    )
    search_seeds = [int(x) for x in args.search_seeds.split(",") if x.strip()]
    confirm_seeds = [int(x) for x in args.confirm_seeds.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    t0 = time.time()

    candidate_list = ACTION_CANDIDATES
    if args.candidate_names:
        wanted = [x.strip() for x in args.candidate_names.split(",") if x.strip()]
        candidate_list = [(n, c) for n, c in ACTION_CANDIDATES if n in wanted]
        for w in wanted:
            if w not in [n for n, _ in candidate_list]:
                raise SystemExit(f"unknown candidate {w}")
    search_rows = []
    for name, cfg in candidate_list:
        layer = ActionLayer(cfg) if cfg else None
        r = evaluate_policy_genesis(
            env, policy, sc, profile, search_seeds, args.search_episodes, 150,
            encoder_offset_correction=corr, action_transform=layer,
        )
        score = _result_score(r)
        search_rows.append({
            "name": name, "config": cfg, "search_success": float(r["success_final_0.05"]),
            "search_mean_err": float(r["mean_final_err"]), "score": score,
        })
        print(f"[action] search {name}: {r['success_final_0.05']:.3f} "
              f"err={r['mean_final_err']:.4f} score={score:.4f}", flush=True)
    search_rows.sort(key=lambda x: -x["score"])
    base_search = next(r for r in search_rows if r["name"] == "none")
    base_confirm = evaluate_policy_genesis(
        env, policy, sc, profile, confirm_seeds, args.confirm_episodes, 150,
        encoder_offset_correction=corr,
    )
    confirm_trials = []
    chosen = None
    for row in search_rows[:2]:
        if row["name"] == "none" or row["score"] <= base_search["score"] + 1e-6:
            continue
        layer = ActionLayer(row["config"])
        rc = evaluate_policy_genesis(
            env, policy, sc, profile, confirm_seeds, args.confirm_episodes, 150,
            encoder_offset_correction=corr, action_transform=layer,
        )
        ok, detail = _accept_candidate(
            rc, base_confirm, min_success_gain=0.05, min_err_gain=0.02, max_err_regress=0.01
        )
        confirm_trials.append({
            "name": row["name"], "config": row["config"],
            "confirm_success": float(rc["success_final_0.05"]),
            "confirm_mean_err": float(rc["mean_final_err"]),
            "accept_detail": detail, "accepted": bool(ok),
        })
        print(f"[action] confirm {row['name']}: {rc['success_final_0.05']:.3f} "
              f"accepted={ok}", flush=True)
        if ok:
            chosen = (row["name"], row["config"], rc)
            break
    chosen_name, chosen_cfg = ("none", {}) if chosen is None else (chosen[0], chosen[1])
    layer = ActionLayer(chosen_cfg) if chosen_cfg else None
    official = evaluate_policy_genesis(
        env, policy, sc, profile, seeds, args.episodes, 150,
        encoder_offset_correction=corr, action_transform=layer,
    )
    base_official = canon["policies"]["online_adapted"]
    out = {
        "engine": "genesis_cpu", "mode": args.mode, "suite": args.suite,
        "robot": robot, "scenario": sc.name,
        "canonical_log": str(canon_path.relative_to(ROOT)),
        "canonical_policy_source": "genesis_online_adapted" if accepted else "base_rejected",
        "canonical_official_success": float(base_official["success_final_0.05"]),
        "canonical_official_mean_err": float(base_official["mean_final_err"]),
        "search": search_rows,
        "base_confirm": {
            "success": float(base_confirm["success_final_0.05"]),
            "mean_err": float(base_confirm["mean_final_err"]),
        },
        "confirm_trials": confirm_trials,
        "selected_action": chosen_name,
        "selected_config": chosen_cfg,
        "official_success": float(official["success_final_0.05"]),
        "official_mean_err": float(official["mean_final_err"]),
        "official_per_seed": official.get("per_seed"),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    outp = Path(args.out)
    if not outp.is_absolute():
        outp = ROOT / outp
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2))
    print(f"[action] selected={chosen_name} official={official['success_final_0.05']:.3f} "
          f"(canonical {base_official['success_final_0.05']:.3f}) saved {outp}", flush=True)


if __name__ == "__main__":
    main()
