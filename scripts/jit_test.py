import sys, time, jax, jax.numpy as jnp
from mujoco_playground import registry
impl = sys.argv[1] if len(sys.argv) > 1 else "jax"
extra = {}
if len(sys.argv) > 2:
    import json; extra = json.loads(sys.argv[2])
print("jax", jax.__version__, "backend", jax.default_backend(), "impl", impl, "extra", extra, flush=True)
env = registry.load("PandaPickCube", config_overrides={"impl": impl, **extra})
print("mjx_model impl:", env.mjx_model.impl, flush=True)
key = jax.random.PRNGKey(0)
t = time.time(); reset = jax.jit(env.reset); s = reset(key); jax.block_until_ready(s.obs)
print("reset jit compile+run:", time.time()-t, "obs", s.obs.shape, flush=True)
t = time.time(); step = jax.jit(env.step)
a = jnp.zeros((env.action_size,), dtype=jnp.float32)
s2 = step(s, a); jax.block_until_ready(s2.obs)
print("step jit compile+run:", time.time()-t, "reward", float(s2.reward), flush=True)
t = time.time()
for i in range(10):
    s2 = step(s2, a); jax.block_until_ready(s2.obs)
print("10 jit steps:", time.time()-t, flush=True)
