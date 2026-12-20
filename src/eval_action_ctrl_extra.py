#!/usr/bin/env python
"""Validate selected action-controller configs on extra seeds 3/4/5."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from action_adaptation import ActionLayer
from cross_engine_genesis import GenesisPickCubeEnv
from cross_engine_genesis_agent import evaluate_policy_genesis, resolve_scenario
from policy_model import load_policy
from robot_envs.profiles import get_profile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrl-json", required=True)
    ap.add_argument("--extra-json", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ctrl = json.loads((ROOT / args.ctrl_json).read_text())
    extra = json.loads((ROOT / args.extra_json).read_text())
    mode = ctrl.get("mode", "group")
    suite = ctrl["suite"]; robot = ctrl.get("robot", "panda"); scen = ctrl["scenario"]
    if mode == "group":
        sc = resolve_scenario(suite, robot, scen)
        pol_path = ROOT / "logs" / "cross_engine_online_policies" / suite / f"{sc.name}.pt"
    elif mode == "robot":
        sc = resolve_scenario("robot_assets", robot, None)
        pol_path = ROOT / "logs" / "cross_engine_online_policies" / "robot_assets" / f"{sc.name}.pt"
    else:
        sc = resolve_scenario(suite, robot, scen)
        short = ctrl.get("short") or "_".join(sc.name.split("_")[:2])
        # ctrl log doesn't store short top-level? derive from scenario & robot
        pol_path = ROOT / "logs" / "cross_engine_online_policies" / suite / f"{robot}__{sc.name}.pt"
    profile = get_profile(robot)
    canon_log = ROOT / extra["canonical_log"]
    oc = json.loads(canon_log.read_text())["online_calibration"]
    corr = oc.get("encoder_offset_correction") if oc.get("accepted") else None
    pol = load_policy(pol_path)
    env = GenesisPickCubeEnv(robot_profile=robot, xml_path=profile.xml_path,
                             space_shift=getattr(sc, "space_shift", None),
                             group_shift=getattr(sc, "group_shift", None),
                             object_spec=getattr(sc, "object_spec", None))
    cfg = ctrl.get("selected_config") or {}
    layer = ActionLayer(cfg) if cfg else None
    r = evaluate_policy_genesis(env, pol, sc, profile, [3, 4, 5], 20, 150,
                                encoder_offset_correction=corr, action_transform=layer)
    base_rows = extra["policies"]["online_adapted"]["results"]
    def pair(a, b):
        ka = {(int(x["seed"]), int(x["episode"])): bool(x["success"]) for x in a}
        kb = {(int(x["seed"]), int(x["episode"])): bool(x["success"]) for x in b}
        ks = sorted(set(ka) & set(kb))
        return [float(ka[k]) - float(kb[k]) for k in ks]
    delta_extra = pair(r["results"], base_rows)
    canon_official = ctrl["canonical_official_success"]
    action_official = ctrl["official_success"]
    canon_120 = (canon_official + sum(1 for x in base_rows if x["success"]) / len(base_rows)) / 2
    action_120 = (action_official + r["success_final_0.05"]) / 2
    out = {
        "ctrl_json": args.ctrl_json, "extra_json": args.extra_json,
        "selected_action": ctrl["selected_action"], "selected_config": cfg,
        "extra_seeds": [3, 4, 5], "extra_success": r["success_final_0.05"],
        "extra_mean_err": r["mean_final_err"],
        "canonical_extra_success": sum(1 for x in base_rows if x["success"]) / len(base_rows),
        "extra_delta": sum(delta_extra) / max(len(delta_extra), 1),
        "official60_canonical": canon_official, "official60_action": action_official,
        "combined120_canonical": canon_120, "combined120_action": action_120,
        "combined120_delta": action_120 - canon_120,
    }
    (ROOT / args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
