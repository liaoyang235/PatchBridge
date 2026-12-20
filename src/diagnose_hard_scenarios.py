#!/usr/bin/env python
"""Physical-feasibility diagnostic for combo/object scenarios with an oracle
scripted Cartesian/IK expert in native MuJoCo (no observation bias/policy).

Answers whether low/zero success object/group scenarios are physically graspable
and transportable under the shifted dynamics, independent of learned policies.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent.scenarios import build_combo_suite, build_object_suite
from perturb import ObjectSpec, ShiftedEnv
from probes import PandaIK
from robot_envs.profiles import get_profile, sample_episode_for_profile


def run_expert(prof, bp, tp, scenario, dz=0.020, transport_steps=52, close_steps=14):
    env = ShiftedEnv(
        space=scenario.space_shift,
        group=scenario.group_shift,
        object_spec=scenario.object_spec,
        robot_profile=prof,
    )
    base = env.base
    ik = PandaIK(base.model, prof)
    gopen = float(prof.gripper_open_ctrl)
    gclosed = float(prof.gripper_closed_ctrl)
    gscale = float(prof.gripper_action_scale)
    obs = env.reset(box_pos=bp, target_pos=tp)
    steps = 0
    qhome = base.ctrl_cmd[:7].copy()
    try:
        q_above = ik.solve(np.array([bp[0], bp[1], max(bp[2] + 0.18, 0.24)]), ik.down_rot, q_init=qhome)
        q_hover = ik.solve(np.array([bp[0], bp[1], bp[2] + 0.09]), ik.down_rot, q_init=q_above)
        q_grasp = ik.solve(np.array([bp[0], bp[1], bp[2] + dz]), ik.down_rot, q_init=q_hover)
        q_tgt = ik.solve(np.array([tp[0], tp[1], tp[2] + dz]), ik.down_rot, q_init=q_grasp)
    except Exception as exc:
        return {"success": False, "error": f"IK failed: {type(exc).__name__}: {exc}", "final_err": 99.0, "lift": 0.0}

    max_lift = [0.0]

    def smooth_to(qt, gt, n, gain=1.0):
        nonlocal obs, steps
        q0 = base.ctrl_cmd[:7].copy()
        for i in range(1, n + 1):
            s = 0.5 * (1.0 - np.cos(np.pi * i / n))
            qd = q0 + (qt - q0) * s
            cur = base.ctrl_cmd
            a = np.r_[
                np.clip((qd - cur[:7]) / 0.04, -1.0, 1.0) * gain,
                np.clip((gt - cur[7]) / gscale, -1.0, 1.0) * 0.8,
            ]
            obs = env.step(a).obs
            steps += 1
            max_lift[0] = max(max_lift[0], float(base.data.xpos[base.obj_body][2] - bp[2]))

    smooth_to(q_above, gopen, 18)
    smooth_to(q_hover, gopen, 10)
    smooth_to(q_grasp, gopen, 12)
    smooth_to(q_grasp, gclosed, close_steps, gain=0.8)
    ntrans = max(8, min(transport_steps, 150 - steps))
    smooth_to(q_tgt, gclosed, ntrans)
    while steps < 150:
        obs = env.step(np.zeros(8, dtype=np.float32)).obs
        steps += 1
        max_lift[0] = max(max_lift[0], float(base.data.xpos[base.obj_body][2] - bp[2]))
    b = base.data.xpos[base.obj_body]
    err = float(np.linalg.norm(b - tp))
    lift = float(b[2] - bp[2])
    # track whether box ever got within 5cm of target at end; also best error
    return {
        "success": bool(err < 0.05),
        "final_err": err,
        "lift": lift,
        "max_lift": float(max_lift[0]),
        "box_xy_err": float(np.linalg.norm(b[:2] - np.asarray(tp)[:2])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="logs/hard_scenario_feasibility.json")
    args = ap.parse_args()
    prof = get_profile("panda")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    out = {}
    for suite, scens in [("combo", build_combo_suite()), ("objects", build_object_suite())]:
        for sc in scens:
            env_probe = ShiftedEnv(space=sc.space_shift, group=sc.group_shift,
                                   object_spec=sc.object_spec, robot_profile=prof)
            init_pos = env_probe.base.init_obj_pos.copy()
            rows = []
            for seed in seeds:
                rng = np.random.default_rng(seed)
                eps = [sample_episode_for_profile(rng, init_pos, prof) for _ in range(args.episodes)]
                for ep_i, (bp, tp) in enumerate(eps):
                    r = run_expert(prof, bp, tp, sc)
                    r.update({"seed": seed, "episode": ep_i,
                              "box_half_h": float((sc.object_spec or ObjectSpec()).half_height),
                              "bp": [float(x) for x in bp], "tp": [float(x) for x in tp]})
                    rows.append(r)
            n = len(rows)
            out[sc.name] = {
                "suite": suite,
                "episodes": n,
                "success_rate": float(np.mean([r.get("success", False) for r in rows])),
                "mean_final_err": float(np.mean([r.get("final_err", 99.0) for r in rows])),
                "mean_lift": float(np.mean([r.get("lift", 0.0) for r in rows])),
                "mean_max_lift": float(np.mean([r.get("max_lift", 0.0) for r in rows])),
                "success_with_lift>4cm": float(np.mean([r.get("success", False) and r.get("max_lift",0)>0.04 for r in rows])),
                "results": rows,
            }
            print(f"{sc.name:45} expert_success={out[sc.name]['success_rate']:.2f} "
                  f"mean_err={out[sc.name]['mean_final_err']:.3f} lift={out[sc.name]['mean_lift']:.3f} "
                  f"max_lift={out[sc.name]['mean_max_lift']:.3f}",
                  flush=True)
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.write_text(json.dumps(out, indent=2))
    print("saved", out_path)


if __name__ == "__main__":
    main()
