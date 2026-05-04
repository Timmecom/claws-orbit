# python_version/bench_devices.py
from __future__ import annotations

import argparse
import time
import numpy as np
import torch

from orbit_env import (
    OBS_DIM,
    MAX_PLANETS,
    RustOrbitWarsVecEnv,
    SB3Opponent,
    resolve_opponent,
)


def bench_sb3_opponent(
    model_path: str,
    device: str,
    num_envs: int,
    num_opps: int,
    iters: int,
) -> None:
    opp = SB3Opponent(model_path, device=torch.device(device), deterministic=False)

    obs = np.random.uniform(
        -1.0,
        1.0,
        size=(num_envs, num_opps, OBS_DIM),
    ).astype(np.float32)

    # Lazy load + warmup
    for _ in range(5):
        _ = opp(obs)

    if device.startswith("cuda"):
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = opp(obs)

    if device.startswith("cuda"):
        torch.cuda.synchronize()

    dt = time.perf_counter() - t0
    obs_count = num_envs * num_opps
    calls_per_sec = iters / dt
    obs_per_sec = obs_count * iters / dt
    ms_per_call = 1000.0 * dt / iters

    print(
        f"sb3_opp,device={device},envs={num_envs},opps={num_opps},iters={iters},"
        f"obs_per_sec={obs_per_sec:,.0f},calls_per_sec={calls_per_sec:,.1f},"
        f"ms_per_call={ms_per_call:.3f}"
    )


def bench_vecenv_with_opponent(
    model_path: str,
    opponent_device: str,
    num_envs: int,
    num_players: int,
    n_steps: int,
) -> None:
    opp = SB3Opponent(model_path, device=torch.device(opponent_device), deterministic=False)

    vec = RustOrbitWarsVecEnv(
        num_envs=num_envs,
        num_players=num_players,
        opponent_fn=opp,
        seed=42,
        auto_reset=True,
        learner_seat_mode="fixed_0",
    )

    obs = vec.reset()
    learner_actions = np.zeros((num_envs, MAX_PLANETS, 3), dtype=np.float32)

    for _ in range(10):
        vec.step_async(learner_actions)
        vec.step_wait()

    if opponent_device.startswith("cuda"):
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_steps):
        vec.step_async(learner_actions)
        vec.step_wait()

    if opponent_device.startswith("cuda"):
        torch.cuda.synchronize()

    dt = time.perf_counter() - t0
    transitions = num_envs * n_steps
    print(
        f"vecenv_sb3,opp_device={opponent_device},envs={num_envs},"
        f"players={num_players},steps={n_steps},"
        f"steps_per_sec={transitions / dt:,.0f},batch_ms={1000.0 * dt / n_steps:.3f}"
    )


def bench_transfer(batch: int, iters: int) -> None:
    if not torch.cuda.is_available():
        print("transfer,cuda_unavailable")
        return

    obs = np.random.uniform(-1.0, 1.0, size=(batch, OBS_DIM)).astype(np.float32)

    for _ in range(10):
        x = torch.as_tensor(obs, device="cuda")
        y = x.cpu().numpy()

    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        x = torch.as_tensor(obs, device="cuda")
        y = x.cpu().numpy()

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    bytes_per_iter = obs.nbytes * 2
    gb_per_sec = (bytes_per_iter * iters) / dt / 1e9

    print(
        f"transfer_roundtrip,batch={batch},iters={iters},"
        f"gb_per_sec={gb_per_sec:.2f},ms_per_iter={1000.0 * dt / iters:.3f}"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--num-players", type=int, default=4)
    p.add_argument("--n-steps", type=int, default=512)
    p.add_argument("--iters", type=int, default=200)
    args = p.parse_args()

    num_opps = max(args.num_players - 1, 1)
    opp_batch = args.num_envs * num_opps

    print("=== Transfer cost ===")
    bench_transfer(batch=opp_batch, iters=args.iters)

    print("=== Raw SB3 opponent inference ===")
    bench_sb3_opponent(
        args.model,
        "cpu",
        num_envs=args.num_envs,
        num_opps=num_opps,
        iters=args.iters,
    )

    if torch.cuda.is_available():
        bench_sb3_opponent(
            args.model,
            "cuda",
            num_envs=args.num_envs,
            num_opps=num_opps,
            iters=args.iters,
        )

    print("=== VecEnv end-to-end with SB3 opponent ===")
    bench_vecenv_with_opponent(
        args.model,
        "cpu",
        num_envs=args.num_envs,
        num_players=args.num_players,
        n_steps=args.n_steps,
    )

    if torch.cuda.is_available():
        bench_vecenv_with_opponent(
            args.model,
            "cuda",
            num_envs=args.num_envs,
            num_players=args.num_players,
            n_steps=args.n_steps,
        )


if __name__ == "__main__":
    main()