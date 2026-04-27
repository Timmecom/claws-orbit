"""Minimal smoke test for orbit_wars_rs.

Build first:
    pip install maturin numpy
    maturin develop --release
"""
import numpy as np
import time

import orbit_wars_rs

NUM_ENVS = 4096
NUM_AGENTS = 2

print(f"OBS_DIM={orbit_wars_rs.OBS_DIM}")
print(f"ACTION_DIM={orbit_wars_rs.ACTION_DIM}")
print(f"MAX_PLANETS={orbit_wars_rs.MAX_PLANETS}")
print(f"MAX_ACTIONS={orbit_wars_rs.MAX_ACTIONS}")

env = orbit_wars_rs.VectorizedOrbitWars(
    num_envs=NUM_ENVS, num_agents=NUM_AGENTS, seed=42, auto_reset=True
)

obs = env.reset()
print("reset obs shape:", obs.shape, obs.dtype)

# Build a null action: from_id=-1, angle=0, ships=0
actions = np.zeros((NUM_ENVS, NUM_AGENTS, orbit_wars_rs.ACTION_DIM), dtype=np.float64)
# mark all slots as "no-op" by setting from_planet_id=-1
for i in range(orbit_wars_rs.MAX_ACTIONS):
    actions[:, :, i * 3] = -1.0

N_STEPS = 200
t0 = time.perf_counter()
for _ in range(N_STEPS):
    result = env.step(actions)
t1 = time.perf_counter()

obs = result["obs"]
reward = result["reward"]
done = result["done"]
mask = result["action_mask"]

print("obs shape:", obs.shape, obs.dtype)
print("reward shape:", reward.shape)
print("done shape:", done.shape, "dones fired:", int(done.sum()))
print("mask shape:", mask.shape)

total_env_steps = NUM_ENVS * N_STEPS
dt = t1 - t0
print(
    f"{total_env_steps} env-steps in {dt:.2f}s -> {total_env_steps / dt:,.0f} steps/sec"
)
