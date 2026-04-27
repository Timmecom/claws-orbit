"""
bench_wrapper.py — profile the Rust batched env end-to-end.

This replaces the old Gym-wrapper benchmark. Now we profile:
    (ONNX opponent inference) + (vectorized action compile) + (Rust step).

Usage:
    python bench_wrapper.py                 # default: 4096 envs x 200 steps, noop opp
    python bench_wrapper.py raw             # raw Rust env, no opponent work
    python bench_wrapper.py onnx            # ONNX opponent on CPU
    python bench_wrapper.py vecenv          # full RustOrbitWarsVecEnv + rule-based opp
    python bench_wrapper.py profile raw     # cProfile
"""
from __future__ import annotations

import cProfile
import os
import pstats
import sys
import time
import warnings

# Silence the torch 2.9+ deprecation warning about the legacy ONNX tracer —
# we opt into it explicitly because the new dynamo-based exporter trips a
# shape-inference fallback on our dummy policy's broadcast log_std.
warnings.filterwarnings("ignore", category=DeprecationWarning, module="torch.onnx")

import numpy as np
import torch
import torch.nn as nn

import orbit_wars_rs
from orbit_env import (
    ACTION_DIM,
    ACTION_LOGITS_PER_PLANET,
    MAX_PLANETS,
    OBS_DIM,
    ONNXOpponent,
    RustOrbitWarsVecEnv,
    random_opponent,
)

NUM_ENVS = 128
N_STEPS = 512

print(N_STEPS)


# ---------------------------------------------------------------------------
# Dummy ONNX policy: (B, OBS_DIM) -> logits shaped (B, MAX_PLANETS * ACTION_LOGITS_PER_PLANET)
# ---------------------------------------------------------------------------
class _DummyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.action_dim = MAX_PLANETS * ACTION_LOGITS_PER_PLANET
        self.net = nn.Linear(OBS_DIM, self.action_dim)

    def forward(self, obs):
        B = obs.shape[0]
        logits = self.net(obs).reshape(B, self.action_dim)
        return (logits,)


def _ensure_dummy_onnx(path: str = "dummy_bench.onnx") -> str:
    if not os.path.exists(path):
        print(f"Creating dummy ONNX policy at {path!r} ...")
        model = _DummyPolicy().eval()
        dummy = torch.zeros((1, OBS_DIM), dtype=torch.float32)
        # Use the legacy tracer (dynamo=False). The new dynamo-based exporter
        # handles dynamic_axes awkwardly and triggers a noisy shape-inference
        # fallback on broadcast log_std; the tracer is clean and is exactly
        # what stable_baselines3 uses to export policies in production.
        torch.onnx.export(
            model, dummy, path,
            input_names=["obs"], output_names=["logits"],
            dynamic_axes={"obs": {0: "batch_size"},
                          "logits": {0: "batch_size"}},
            opset_version=18,
            dynamo=False,
        )
    return path


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
def bench_raw(num_envs: int = NUM_ENVS, n_steps: int = N_STEPS, num_agents: int = 4) -> None:
    """Pure Rust throughput: no Python-side opponent, just null actions."""
    print(f"[raw] {num_envs} envs x {n_steps} steps x {num_agents} agents")
    env = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=num_envs, num_agents=num_agents, seed=42, auto_reset=True
    )
    actions = np.full((num_envs, num_agents, ACTION_DIM), -1.0, dtype=np.float64)

    env.reset()
    # warmup
    for _ in range(10):
        env.step(actions)

    t0 = time.perf_counter()
    for _ in range(n_steps):
        env.step(actions)
    dt = time.perf_counter() - t0

    total = num_envs * n_steps
    print(f"  {total:,} env-steps in {dt:.2f}s -> {total/dt:,.0f} steps/sec  ({dt*1000/n_steps:.2f} ms/batch)")


def bench_onnx(num_envs: int = NUM_ENVS, n_steps: int = N_STEPS, num_agents: int = 4) -> None:
    """Rust env + ONNX opponent via the new integrated step_compile path.

    Identical shape to the real training hot loop: Rust does compile+step+
    normalize+reward; Python only runs the opponent forward and stacks actions.
    """
    print(f"[onnx] {num_envs} envs x {n_steps} steps x {num_agents} agents")
    path = _ensure_dummy_onnx()
    opp = ONNXOpponent(path, deterministic=False)

    env = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=num_envs, num_agents=num_agents, seed=42, auto_reset=True
    )
    nn_buf = np.empty((num_envs, num_agents, MAX_PLANETS, 3), dtype=np.float32)

    r0 = env.reset_learner(0)
    # Learner obs is unused here (no learner policy in this bench); we only
    # drive the opponent. We still allocate a zero learner action each step
    # so the env has a full (num_agents, ...) action buffer.
    opp_obs = np.asarray(r0["opp_obs"])

    # warmup
    for _ in range(5):
        nn_buf[:, 0].fill(0.0)  # learner noop
        nn_buf[:, 1:] = opp(opp_obs)
        r = env.step_compile(nn_buf, 0)
        opp_obs = np.asarray(r["opp_obs"])

    t0 = time.perf_counter()
    for _ in range(n_steps):
        nn_buf[:, 0].fill(0.0)
        nn_buf[:, 1:] = opp(opp_obs)
        r = env.step_compile(nn_buf, 0)
        opp_obs = np.asarray(r["opp_obs"])
    dt = time.perf_counter() - t0

    total = num_envs * n_steps
    print(f"  {total:,} env-steps in {dt:.2f}s -> {total/dt:,.0f} steps/sec")


def bench_vecenv(num_envs: int = NUM_ENVS, n_steps: int = N_STEPS, num_agents: int = 4) -> None:
    """Full SB3 VecEnv bridge + rule-based opponent.

    Uses the Rust-native random opponent (`opponent_fn="rust_random"`) which
    samples legal actions per env in parallel — the Python `random_opponent`
    used to dominate the bench at ~1.25s in `_sample_masked_indices`.
    """
    print(f"[vecenv] {num_envs} envs x {n_steps} steps x {num_agents} agents")
    vec = RustOrbitWarsVecEnv(
        num_envs=num_envs, num_players=num_agents,
        opponent_fn="rust_random", seed=42, auto_reset=True,
    )
    obs = vec.reset()
    learner_actions = np.random.uniform(-1.0, 1.0, size=(num_envs, MAX_PLANETS, 3)).astype(np.float32)

    # warmup
    for _ in range(5):
        vec.step_async(learner_actions)
        obs, rew, done, infos = vec.step_wait()

    t0 = time.perf_counter()
    for _ in range(n_steps):
        vec.step_async(learner_actions)
        obs, rew, done, infos = vec.step_wait()
    dt = time.perf_counter() - t0

    total = num_envs * n_steps
    print(f"  {total:,} env-steps in {dt:.2f}s -> {total/dt:,.0f} steps/sec")
    print(f"  last reward[:5]: {rew[:5]}")
    print(f"  dones this batch: {int(done.sum())}/{num_envs}")


def _profile(func, *args, n_steps: int = 50, **kwargs) -> None:
    kwargs["n_steps"] = n_steps
    prof = cProfile.Profile()
    prof.enable()
    func(*args, **kwargs)
    prof.disable()
    pstats.Stats(prof).sort_stats("cumulative").print_stats(25)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    args = sys.argv[1:]
    mode = args[0] if args else "vecenv"

    if mode == "profile":
        target = args[1] if len(args) > 1 else "raw"
        fn = {"raw": bench_raw, "onnx": bench_onnx, "vecenv": bench_vecenv}[target]
        _profile(fn, n_steps=50)
    elif mode == "raw":
        bench_raw()
    elif mode == "onnx":
        bench_onnx()
    elif mode == "vecenv":
        bench_vecenv()
    else:
        print(f"Unknown mode {mode!r}.  Use: raw | onnx | vecenv | profile [raw|onnx|vecenv]")
        sys.exit(1)
