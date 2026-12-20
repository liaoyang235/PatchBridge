#!/usr/bin/env python
"""Evaluate saved canonical cross-engine policies on additional official seeds."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cross_engine_genesis import GenesisPickCubeEnv
from cross_engine_genesis_agent import evaluate_policy_genesis, resolve_scenario
from policy_model import load_policy
from robot_envs.profiles import get_profile


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["group", "robot", "matrix"])
    ap.add_argument("--suite", default="combo")
    ap.add_argument("--robot", default="panda")
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--short", default=None)
    ap.add_argument("--seeds", default="3,4,5")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.mode == "group":
        sc = resolve_scenario(args.suite, "panda", args.scenario)
        robot = getattr(sc, "robot_id", None) or "panda"
        short = args.short or "_".join(sc.name.split("_")[:2])
        canon_path = ROOT / "logs" / f"cross_engine_{args.suite}_online_{short}.json"
        transfer_path = ROOT / "logs" / f"cross_engine_transfer60_{args.suite}_{short}.json"
        online_policy_path = ROOT / "logs" / "cross_engine_online_policies" / args.suite / f"{sc.name}.pt"
    elif args.mode == "robot":
        sc = resolve_scenario("robot_assets", args.robot, None)
        robot = args.robot
        canon_path = ROOT / "logs" / f"cross_engine_genesis_online_robot_assets_{robot}.json"
        transfer_path = ROOT / "logs" / f"cross_engine_genesis_agent_robot_assets_{robot}.json"
        online_policy_path = ROOT / "logs" / "cross_engine_online_policies" / "robot_assets" / f"{sc.name}.pt"
    else:
        sc = resolve_scenario(args.suite, args.robot, args.scenario)
        robot = args.robot
        short = args.short or "_".join(sc.name.split("_")[:2])
        canon_path = ROOT / "logs" / f"cross_engine_matrix_{robot}_{short}.json"
        transfer_path = None
        online_policy_path = (ROOT / "logs" / "cross_engine_online_policies" / args.suite
                              / f"{robot}__{sc.name}.pt")
    profile = get_profile(robot)
    env = GenesisPickCubeEnv(
        robot_profile=robot, xml_path=profile.xml_path,
        space_shift=getattr(sc, "space_shift", None),
        group_shift=getattr(sc, "group_shift", None),
        object_spec=getattr(sc, "object_spec", None),
    )
    canon = json.loads(canon_path.read_text())
    oc = canon["online_calibration"]
    base_path = _abs(canon.get("base_policy") or "logs/exported_policy/base_20m/policy.pt")
    base_policy = load_policy(base_path)
    online_policy = load_policy(online_policy_path)
    online_corr = oc.get("encoder_offset_correction") if oc.get("accepted") else None
    t0 = time.time()
    out = {
        "mode": args.mode, "suite": args.suite, "scenario": sc.name, "robot": robot,
        "short": short if args.mode != "robot" else args.robot,
        "seeds": seeds, "episodes": args.episodes,
        "canonical_log": str(canon_path.relative_to(ROOT)),
        "online_policy": str(online_policy_path.relative_to(ROOT)),
        "online_corr": online_corr,
        "policies": {},
    }
    print(f"[extra] eval start {args.mode}/{sc.name}/{robot} seeds={seeds}", flush=True)
    out["policies"]["base"] = evaluate_policy_genesis(
        env, base_policy, sc, profile, seeds, args.episodes, 150, None,
    )
    print(f"[extra] base {out['policies']['base']['success_final_0.05']:.3f} "
          f"elapsed={time.time()-t0:.1f}s", flush=True)
    out["policies"]["online_adapted"] = evaluate_policy_genesis(
        env, online_policy, sc, profile, seeds, args.episodes, 150, online_corr,
    )
    print(f"[extra] online {out['policies']['online_adapted']['success_final_0.05']:.3f} "
          f"elapsed={time.time()-t0:.1f}s", flush=True)
    if transfer_path is not None and transfer_path.exists():
        meta = json.loads(transfer_path.read_text())
        if args.mode == "group":
            tpol_path = meta.get("agent_policy")
            tcorr = meta.get("encoder_offset_correction")
        else:
            tpol_path = meta.get("agent_policy")
            tcorr = meta.get("encoder_offset_correction")
        if tpol_path:
            tpol = load_policy(_abs(tpol_path))
            out["policies"]["transfer"] = evaluate_policy_genesis(
                env, tpol, sc, profile, seeds, args.episodes, 150, tcorr,
            )
            out["transfer_policy"] = str(_abs(tpol_path).relative_to(ROOT))
            out["transfer_corr"] = tcorr
            print(f"[extra] transfer {out['policies']['transfer']['success_final_0.05']:.3f} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)
    out["elapsed_sec"] = round(time.time() - t0, 1)
    outp = _abs(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=2))
    print(f"[extra] saved {outp}", flush=True)


if __name__ == "__main__":
    main()
