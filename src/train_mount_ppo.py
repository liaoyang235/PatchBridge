#!/usr/bin/env python
"""Fine-tune a MuJoCo Playground PandaPickCube policy for a robot mounting pose.

This is a thin wrapper around the upstream train_jax_ppo.py: it injects the
robot base mount (pos + quat_wxyz on body `link0`) into the Panda XML assets at
runtime, then runs PPO (optionally restoring the horizontal base checkpoint) so
a mount-adapted policy can be trained without modifying the installed package.

Example:
  python src/train_mount_ppo.py --mount=tilted_x45 \
    --env_name=PandaPickCube --impl=warp --num_timesteps=2000000 --num_envs=2048 \
    --num_evals=2 --run_evals=True --num_videos=0 \
    --load_checkpoint_path=logs/base_policy_20m/PandaPickCube-20261214-125010/checkpoints \
    --warp_kernel_cache_dir=/data1/ly/franka-sim2sim/logs/warp_cache \
    --logdir=/data1/ly/franka-sim2sim/logs/mount_adapted/tilted_x45
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from perturb import ROBOT_MOUNTS  # noqa: E402


def main():
    argv = sys.argv[1:]
    mount_name = "horizontal_table"
    kept = []
    for a in argv:
        if a.startswith("--mount="):
            mount_name = a.split("=", 1)[1]
        else:
            kept.append(a)
    if mount_name not in ROBOT_MOUNTS:
        raise SystemExit(f"unknown --mount {mount_name}; choices: {sorted(ROBOT_MOUNTS)}")
    mount = ROBOT_MOUNTS[mount_name]

    from mujoco_playground._src.manipulation.franka_emika_panda import panda
    orig_get_assets = panda.get_assets

    def patched_get_assets():
        assets = dict(orig_get_assets())
        xml = assets["mjx_panda.xml"].decode()
        pos = " ".join(f"{x:.8f}" for x in mount.pos)
        quat = " ".join(f"{x:.8f}" for x in mount.quat_wxyz)
        old = '<body name="link0" childclass="panda">'
        new = f'<body name="link0" pos="{pos}" quat="{quat}" childclass="panda">'
        if old not in xml:
            raise RuntimeError("could not find link0 body tag in mjx_panda.xml")
        xml = xml.replace(old, new, 1)
        assets["mjx_panda.xml"] = xml.encode()
        return assets

    panda.get_assets = patched_get_assets
    print(f"[train_mount_ppo] mount={mount_name} pos={mount.pos} quat={mount.quat_wxyz}")

    upstream = "/opt/mujoco_playground_rss2025/learning/train_jax_ppo.py"
    sys.argv = [upstream] + kept
    runpy.run_path(upstream, run_name="__main__")


if __name__ == "__main__":
    main()
