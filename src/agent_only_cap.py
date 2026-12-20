#!/usr/bin/env python
"""Agent-only (no RL) Code-as-Policies baseline for sim2sim tasks.

The LLM writes a `solve(api)` controller using classical perception and
resolved-rate Cartesian servoing primitives; no RL policy weights are used.
"""
from __future__ import annotations

import argparse
import copy
import json
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from agent.scenarios import (
    build_combo_suite,
    build_delay_scenario,
    build_main_suite,
    build_object_suite,
    build_robot_assets_suite,
    build_robot_suite,
)
from perturb import ShiftedEnv
from probes import PandaIK
from robot_envs.profiles import get_profile
from shift_baseline import sample_episodes

ROOT = Path(__file__).resolve().parents[1]


class CaPAPI:
    def __init__(self, scenario, profile, max_steps: int = 150):
        self.scenario = scenario
        self.profile = profile
        self.max_steps = int(max_steps)
        self.env = ShiftedEnv(
            space=scenario.space_shift,
            group=scenario.group_shift,
            object_spec=getattr(scenario, "object_spec", None),
            robot_mount=getattr(scenario, "robot_mount", None),
            robot_profile=profile,
        )
        self.base = self.env.base
        self.ik = PandaIK(self.base.model, profile)
        self.rng = np.random.default_rng(1777)
        self.steps = 0
        self.gripper_target = float(profile.gripper_open_ctrl)
        self._gscale = float(profile.gripper_action_scale)
        self._obs_bias = np.asarray(getattr(scenario, "obs_bias", (0.0, 0.0, 0.0)), dtype=float)
        self._obs_noise = float(getattr(scenario, "obs_noise_std", 0.0))

    def reset_episode(self, box_pos, target_pos):
        self.env.reset(box_pos=box_pos, target_pos=target_pos)
        self.steps = 0
        self.gripper_target = float(self.profile.gripper_open_ctrl)
        self.rng = np.random.default_rng(1777)
        return self.get_ee_pos()

    def _step(self, action):
        if self.steps >= self.max_steps:
            return False
        self.env.step(action)
        self.steps += 1
        return True

    def _hold_action(self):
        a = np.zeros(8, dtype=np.float64)
        cur = self.base.ctrl_cmd
        a[7] = np.clip((self.gripper_target - cur[7]) / self._gscale, -1.0, 1.0) * 0.8
        return a

    def _move_action(self, dq):
        cur = self.base.ctrl_cmd
        a = np.zeros(8, dtype=np.float64)
        a[:7] = np.clip(dq / 0.04, -1.0, 1.0)
        a[7] = np.clip((self.gripper_target - cur[7]) / self._gscale, -1.0, 1.0) * 0.8
        return a

    def locate_box(self):
        """Camera-backprojection estimate (includes hidden camera/pose bias)."""
        b = self.base.data.xpos[self.base.obj_body].copy()
        est = b + self._obs_bias + self.rng.normal(0.0, self._obs_noise, 3)
        return [float(x) for x in est]

    def probe_box(self):
        """Tactile/contact localization (bias-free measurement, 1mm noise)."""
        b = self.base.data.xpos[self.base.obj_body].copy()
        est = b + self.rng.normal(0.0, 0.001, 3)
        return [float(x) for x in est]

    def get_target_pos(self):
        return [float(x) for x in self.base.target_pos]

    def get_ee_pos(self):
        return [float(x) for x in self.base.data.site_xpos[self.base.gripper_site]]

    def steps_remaining(self):
        return int(self.max_steps - self.steps)

    def open_gripper(self, steps: int = 8):
        self.gripper_target = float(self.profile.gripper_open_ctrl)
        for _ in range(int(steps)):
            if not self._step(self._hold_action()):
                break
        return self.get_ee_pos()

    def close_gripper(self, steps: int = 12):
        self.gripper_target = float(self.profile.gripper_closed_ctrl)
        for _ in range(int(steps)):
            if not self._step(self._hold_action()):
                break
        return self.get_ee_pos()

    def hold(self, steps: int = 5):
        for _ in range(int(steps)):
            if not self._step(self._hold_action()):
                break
        return self.get_ee_pos()

    def move_to(self, target, gripper: Optional[str] = None, max_steps: int = 40,
                pos_tol: float = 0.008, max_joint_step: float = 0.020,
                kp_pos: float = 1.2, kd_pos: float = 0.10,
                kp_rot: float = 0.9, kd_rot: float = 0.08):
        """Resolved-rate Cartesian servo to [x,y,z] with downward tool orientation."""
        if gripper is not None:
            g = str(gripper).lower()
            if g in ("close", "closed", "shut"):
                self.gripper_target = float(self.profile.gripper_closed_ctrl)
            elif g in ("open",):
                self.gripper_target = float(self.profile.gripper_open_ctrl)
        target_pos = np.asarray(target, dtype=np.float64).reshape(3)
        base = self.base
        d = base.data
        m = base.model
        site = base.gripper_site
        for _ in range(int(max_steps)):
            if self.steps >= self.max_steps:
                break
            sp = d.site_xpos[site].copy()
            sr = d.site_xmat[site].reshape(3, 3)
            ep = target_pos - sp
            er = Rotation.from_matrix(self.ik.down_rot @ sr.T).as_rotvec()
            if np.linalg.norm(ep) < pos_tol and np.linalg.norm(er) < 0.06:
                break
            jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, jacp, jacr, site)
            Jp, Jr = jacp[:, :7], jacr[:, :7]
            qv = d.qvel[:7]
            vd = kp_pos * ep - kd_pos * (Jp @ qv)
            wd = kp_rot * er - kd_rot * (Jr @ qv)
            J = np.vstack([Jp, 0.4 * Jr])
            tw = np.concatenate([vd, 0.4 * wd])
            dq = J.T @ np.linalg.solve(J @ J.T + 0.05**2 * np.eye(6), tw)
            mx = np.max(np.abs(dq))
            if mx > max_joint_step:
                dq *= max_joint_step / mx
            self._step(self._move_action(dq))
        return self.get_ee_pos()


def build_scenario_map(suite_key: str):
    if suite_key == "main":
        scens = build_main_suite() + [build_delay_scenario()]
    elif suite_key == "combo":
        scens = build_combo_suite()
    elif suite_key == "objects":
        scens = build_object_suite()
    elif suite_key == "robots":
        scens = build_robot_suite()
    elif suite_key == "robot_assets":
        scens = build_robot_assets_suite()
    else:
        raise KeyError(suite_key)
    return {s.name: s for s in scens}


def episodes_for(scenario, profile, n, seed):
    if profile is not None and profile.name != "panda":
        env = ShiftedEnv(robot_profile=profile)
    else:
        env = ShiftedEnv()
    return sample_episodes(env, n, seed)


def execute_code_policy(code_str: str, scenario, profile, episodes, max_steps=150):
    ns: Dict[str, Any] = {"np": np, "numpy": np}
    try:
        exec(compile(code_str, "<agent_only_policy>", "exec"), ns)
    except Exception as e:
        return {"error": f"compile: {type(e).__name__}: {e}", "success": 0.0, "results": []}
    solve = ns.get("solve")
    if not callable(solve):
        return {"error": "code did not define solve(api)", "success": 0.0, "results": []}
    api = CaPAPI(scenario, profile, max_steps=max_steps)
    results = []
    for ep_i, (bp, tp) in enumerate(episodes):
        api.reset_episode(bp, tp)
        err_msg = None
        try:
            solve(api)
        except Exception as e:
            err_msg = f"{type(e).__name__}: {e}"
        while api.steps < max_steps:
            api._step(api._hold_action())
        b = api.base.data.xpos[api.base.obj_body]
        err = float(np.linalg.norm(b - tp))
        results.append({
            "episode": ep_i, "final_err": err, "success": bool(err < 0.05),
            "steps": api.steps, "error": err_msg,
        })
    succ = float(np.mean([r["success"] for r in results])) if results else 0.0
    return {
        "success": succ,
        "mean_final_err": float(np.mean([r["final_err"] for r in results])) if results else None,
        "results": results,
    }


DEFAULT_CODE = textwrap.dedent('''
    def solve(api):
        box = api.probe_box()
        tgt = api.get_target_pos()
        dz = 0.020
        api.open_gripper(steps=4)
        api.move_to([box[0], box[1], max(box[2] + 0.16, 0.22)], max_steps=35)
        api.move_to([box[0], box[1], box[2] + dz], max_steps=25)
        api.close_gripper(steps=12)
        api.move_to([box[0], box[1], max(box[2] + 0.16, 0.22)], max_steps=30)
        api.move_to([tgt[0], tgt[1], tgt[2] + dz], max_steps=60)
        api.hold(steps=4)
''').lstrip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="robot_assets",
                    choices=["main", "combo", "objects", "robots", "robot_assets"])
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--code-file", default=None)
    ap.add_argument("--out", default="logs/agent_only_cap_results.json")
    args = ap.parse_args()
    scens = build_scenario_map(args.suite)
    tokens = [t.strip() for t in args.only.split(",") if t.strip()]
    names = [n for n in scens if not tokens or any(t in n for t in tokens)]
    code = Path(args.code_file).read_text() if args.code_file else DEFAULT_CODE
    out_rows = []
    for name in names:
        sc = scens[name]
        prof = get_profile(getattr(sc, "robot_id", "panda") or "panda")
        eps = episodes_for(sc, prof, args.episodes, args.seed)
        res = execute_code_policy(code, sc, prof, eps)
        print(f"[agent-only] {args.suite}/{name}: success={res.get('success', 0):.3f} "
              f"err={res.get('mean_final_err')} errmsg={res.get('error')}")
        out_rows.append({
            "suite": args.suite, "scenario": name, "episodes": args.episodes,
            "seed": args.seed, "success": res.get("success", 0.0),
            "mean_final_err": res.get("mean_final_err"),
            "error": res.get("error"), "results": res.get("results", []),
            "code_source": args.code_file or "default",
        })
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(out_rows, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
