#!/usr/bin/env python
"""Train a MuJoCo Playground PPO policy for a custom robot task.

Currently registers `XArmPickCube` (UFactory xArm7 task) and runs the upstream
MuJoCo Playground PPO trainer. Usage mirrors train_jax_ppo.py with
--env_name=XArmPickCube.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    import os
    # Extract custom --robot_profile flag before passing argv to upstream trainer.
    profile = "xarm7"
    raw_args = sys.argv[1:]
    filtered = []
    i = 0
    while i < len(raw_args):
        a = raw_args[i]
        if a.startswith("--robot_profile="):
            profile = a.split("=", 1)[1]
            i += 1
            continue
        if a == "--robot_profile" and i + 1 < len(raw_args):
            profile = raw_args[i + 1]
            i += 2
            continue
        filtered.append(a)
        i += 1
    os.environ["ROBOT_PROFILE"] = profile

    from robot_envs.xarm7_pick import XArmPickCube, default_config as xarm_cfg
    from robot_envs.robot_pick import RobotPickCube, default_config as robot_cfg
    import mujoco_playground
    from mujoco_playground import manipulation, registry
    from mujoco_playground.config import manipulation_params

    env_classes = {"XArmPickCube": XArmPickCube, "RobotPickCube": RobotPickCube}
    cfg_fns = {"XArmPickCube": xarm_cfg, "RobotPickCube": robot_cfg}
    for name, cls in env_classes.items():
        manipulation._envs[name] = cls
        manipulation._cfgs[name] = cfg_fns[name]
        if name not in manipulation.ALL_ENVS:
            manipulation.ALL_ENVS = tuple(manipulation.ALL_ENVS) + (name,)
        if name not in registry.ALL_ENVS:
            registry.ALL_ENVS = tuple(registry.ALL_ENVS) + (name,)

    orig_ppo_cfg = manipulation_params.brax_ppo_config

    def patched_ppo_cfg(env_name, impl=None):
        if env_name in ("XArmPickCube", "RobotPickCube"):
            return orig_ppo_cfg("PandaPickCube", impl)
        return orig_ppo_cfg(env_name, impl)

    manipulation_params.brax_ppo_config = patched_ppo_cfg
    print(f"[train_robot_ppo] registered XArmPickCube/RobotPickCube (ROBOT_PROFILE={profile})")

    upstream = "/opt/mujoco_playground_rss2025/learning/train_jax_ppo.py"
    sys.argv = [upstream] + filtered
    runpy.run_path(upstream, run_name="__main__")


if __name__ == "__main__":
    main()
