"""Smoke test: JAX GPU backend, MuJoCo, and MuJoCo Playground PandaPickCube."""
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")

import jax
import jax.numpy as jnp
import mujoco

print("jax:", jax.__version__, "backend:", jax.default_backend())
print("devices:", jax.devices())
print("mujoco:", mujoco.__version__)

from mujoco_playground import registry

print("Panda envs:", [e for e in registry.ALL_ENVS if "Panda" in e])
env = registry.load("PandaPickCube", config_overrides={"impl": "jax"})
print("xml_path:", env.xml_path)
print("action_size:", env.action_size)
print("observation_size:", env.observation_size)
print("mj_model nq/nv/nu:", env.mj_model.nq, env.mj_model.nv, env.mj_model.nu)

key = jax.random.PRNGKey(0)
state = env.reset(key)
print("reset obs shape:", state.obs.shape, "dtype:", state.obs.dtype)
action = jnp.zeros((env.action_size,), dtype=jnp.float32)
state = env.step(state, action)
print("step reward:", float(state.reward), "done:", float(state.done))
print("SMOKE OK")
