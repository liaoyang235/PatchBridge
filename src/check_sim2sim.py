#!/usr/bin/env python
"""Parity check: native MuJoCo replica vs MuJoCo Playground (MJX/warp) env.

Starts both engines from the exact same state (qpos/qvel/ctrl/mocap from
Playground `reset`), applies the same action sequence, and compares obs,
qpos/qvel, reward at every step. This establishes the nominal sim2sim gap.

Usage:
  python src/check_sim2sim.py --steps 20 --seed 0 --action_scale 0.5
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from mujoco_playground import registry

from native_env import NativePandaPickCube


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default="warp", choices=["warp", "jax"])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--action_scale", type=float, default=0.5, help="uniform random action in [-s, s]")
    args = ap.parse_args()

    env = registry.load("PandaPickCube", config_overrides={"impl": args.impl})
    state = env.reset(jax.random.PRNGKey(args.seed))
    obs_jax0 = np.asarray(state.obs)

    # Build native env on the exact same MjModel instance (same compiled XML).
    native = NativePandaPickCube(model=env.mj_model)
    data = mujoco.MjData(native.model)
    data.qpos[:] = np.asarray(state.data.qpos)
    data.qvel[:] = np.asarray(state.data.qvel)
    data.ctrl[:] = np.asarray(state.data.ctrl)
    data.mocap_pos[:] = np.asarray(state.data.mocap_pos)
    data.mocap_quat[:] = np.asarray(state.data.mocap_quat)
    mujoco.mj_forward(native.model, data)
    native.data = data
    native.target_pos = np.asarray(state.info["target_pos"], dtype=np.float64)
    native.target_quat = data.mocap_quat[native.mocap_target].copy()
    native.reached_box = float(np.asarray(state.info["reached_box"]))

    obs_nat0 = native.get_obs()
    d_obs0 = np.max(np.abs(obs_nat0 - obs_jax0.astype(np.float32)))
    print(f"[init] obs max abs diff: {d_obs0:.3e}")
    print(
        "[note] Playground reset obs has zeroed kinematics blocks (mjx make_data "
        "does not run forward); native reset runs mj_forward, so post-step obs "
        "are the meaningful comparison."
    )
    print(f"[init] jax target_pos={native.target_pos}, box_pos={data.qpos[native.obj_qposadr:native.obj_qposadr+3]}")

    rng = np.random.default_rng(args.seed + 12345)
    actions = rng.uniform(-args.action_scale, args.action_scale, size=(args.steps, 8)).astype(np.float32)

    jit_step = jax.jit(env.step)
    max_diffs = {"qpos": 0.0, "qvel": 0.0, "obs": 0.0, "reward": 0.0}
    for t in range(args.steps):
        action = actions[t]
        state = jit_step(state, jnp.asarray(action))
        res = native.step(action.astype(np.float64))

        qpos_j = np.asarray(state.data.qpos)
        qvel_j = np.asarray(state.data.qvel)
        obs_j = np.asarray(state.obs)
        reward_j = float(np.asarray(state.reward))

        d = {
            "qpos": float(np.max(np.abs(np.asarray(data.qpos) - qpos_j))),
            "qvel": float(np.max(np.abs(np.asarray(data.qvel) - qvel_j))),
            "obs": float(np.max(np.abs(res.obs - obs_j.astype(np.float32)))),
            "reward": float(abs(res.reward - reward_j)),
        }
        for k, v in d.items():
            max_diffs[k] = max(max_diffs[k], v)
        if t < 3 or t == args.steps - 1:
            print(f"[step {t:3d}] " + " ".join(f"{k}={v:.3e}" for k, v in d.items()))

    print("=== max abs diffs over steps ===")
    for k, v in max_diffs.items():
        print(f"  {k}: {v:.3e}")
    # Same physics: only box-floor contact transient differs slightly between
    # the MuJoCo Warp and native MuJoCo contact solvers, and decays to ~1e-6.
    ok = max_diffs["obs"] < 1e-2 and max_diffs["qpos"] < 1e-3 and max_diffs["reward"] < 1e-3
    print("PARITY OK" if ok else "PARITY WARN: diffs larger than expected")


if __name__ == "__main__":
    main()
