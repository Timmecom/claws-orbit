"""
bench_train_loop.py -- CPU-only rollout-shaped timing harness.

This does not train PPO. It times the same high-level stages used by rollout
collection so we can see whether Python-side tensor conversion, policy forward,
env stepping, or host-device copies are dominating.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from orbit_env import MAX_PLANETS, OrbitWarsTransformerPolicy, RustOrbitWarsVecEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CPU-only rollout timing harness")
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--num-players", type=int, default=4)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    device = torch.device("cpu")

    vec = RustOrbitWarsVecEnv(
        num_envs=args.num_envs,
        num_players=args.num_players,
        opponent_fn="rust_random",
        seed=args.seed,
        auto_reset=True,
    )
    policy = OrbitWarsTransformerPolicy(
        observation_space=vec.observation_space,
        action_space=vec.action_space,
        lr_schedule=lambda _: 0.0,
        d_model=64,
        nhead=4,
        num_layers=2,
        dropout=0.0,
        log_std_min=-4.0,
        log_std_max=0.0,
    ).to(device)
    policy.eval()

    obs = vec.reset()
    timings = {
        "obs_to_tensor": 0.0,
        "policy_forward": 0.0,
        "action_to_numpy": 0.0,
        "env_step": 0.0,
    }

    with torch.inference_mode():
        for _ in range(args.steps):
            t0 = time.perf_counter()
            obs_tensor = torch.as_tensor(obs, device=device)
            timings["obs_to_tensor"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            actions, _, _ = policy(obs_tensor)
            timings["policy_forward"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            action_np = actions.detach().cpu().numpy().reshape(args.num_envs, MAX_PLANETS, 3)
            timings["action_to_numpy"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            vec.step_async(action_np.astype(np.float32, copy=False))
            obs, _, _, _ = vec.step_wait()
            timings["env_step"] += time.perf_counter() - t0

    total = sum(timings.values())
    print(f"rollout_loop,envs={args.num_envs},players={args.num_players},steps={args.steps}")
    for key, value in timings.items():
        pct = (100.0 * value / total) if total > 0 else 0.0
        print(f"{key},seconds={value:.4f},pct={pct:.1f},per_step_ms={(value * 1000.0 / args.steps):.3f}")


if __name__ == "__main__":
    main()
