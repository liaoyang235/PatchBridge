#!/usr/bin/env python
"""Use the DeepSeek API to write the Agent-only (Code-as-Policies) solve(api) controller."""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import requests

SYSTEM = "You are an expert robotic manipulation coding agent. Return only Python code in one ```python block."

API_DOC = """
API available inside solve(api) (already imported; numpy is available as np):
- api.probe_box() -> [x, y, z]: bias-free tactile localization of the target object.
- api.locate_box() -> [x, y, z]: camera/VLM estimate (may have hidden calibration bias).
- api.get_target_pos() -> [x, y, z]: target placement center in the world frame.
- api.get_ee_pos() -> [x, y, z]: current gripper tool-center point.
- api.open_gripper(steps=8) -> moves gripper open for `steps` control ticks.
- api.close_gripper(steps=12) -> moves gripper closed for `steps` control ticks.
- api.hold(steps=5) -> hold current arm pose and gripper command.
- api.move_to(target_xyz, gripper=None, max_steps=40, pos_tol=0.008,
             max_joint_step=0.020, kp_pos=1.2, kd_pos=0.10,
             kp_rot=0.9, kd_rot=0.08) -> resolved-rate Cartesian servo to target_xyz
  with downward tool orientation; `gripper` can be "open"/"closed" to update the
  gripper target while moving.
- api.steps_remaining() -> remaining control ticks in the 150-step episode budget.

Task: pick the object on the table and place it at the target position, then hold it
there until the episode ends. The robot may be a 7-DOF Panda/xArm7/Kinova/KUKA/
Rizon/FR3/G1 arm with a parallel-jaw gripper; objects may vary in shape/size/density
and the workspace may have calibration shifts. No RL policy/checkpoint is available;
you must write a robust classical perception + Cartesian servo program. Keep the
whole episode within 150 control ticks (api.steps_remaining()). A good grasp uses the
tool center near the object center raised ~0.02 m vertically; close the gripper and
hold it closed while carrying, and do not release the object at the target.
Return Python defining `def solve(api): ...`.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="logs/agent_only/generated_policy.py")
    ap.add_argument("--raw-out", default="logs/agent_only/response.json")
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com/v1"))
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--extra", default="")
    args = ap.parse_args()
    key = os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    if not key:
        raise SystemExit("OPENAI_API_KEY not set")
    payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": API_DOC + ("\n" + args.extra if args.extra else "")},
        ],
        "temperature": 0.0,
    }
    url = args.base_url.rstrip("/") + "/chat/completions"
    resp = requests.post(url, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=180)
    resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"]["content"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = Path(args.raw_out)
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(json.dumps(data, indent=2)[:20000])
    m = re.search(r"```(?:python)?\s*(.*?)```", content, re.S)
    code = m.group(1).strip() if m else content.strip()
    out.write_text(code + "\n")
    print("saved", out)
    print(code)


if __name__ == "__main__":
    main()
