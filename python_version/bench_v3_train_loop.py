"""
bench_v3_train_loop.py -- rollout-shaped V3 timing harness.

This does not train PPO. It times the same broad stages that dominate rollout
collection so env/wrapper work can be separated from policy forward time.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PY_DIR = Path(__file__).resolve().parent
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

from orbit_wars_rs_bootstrap import ensure_orbit_wars_rs

orbit_wars_rs = ensure_orbit_wars_rs()
if not hasattr(orbit_wars_rs, "VectorizedOrbitWarsV3"):
    raise RuntimeError(
        "Imported orbit_wars_rs has no VectorizedOrbitWarsV3. "
        "Run `.venv\\Scripts\\python.exe -m maturin develop --release`."
    )

import numpy as np
import torch

from orbit_env_v3 import OrbitWarsTransformerPolicyV3, RustOrbitWarsVecEnvV3, V3_MAX_NORMAL_PLANETS


def sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V3 rollout-shaped timing harness")
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--players", type=int, default=4)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--opponent", type=str, default="rust_random")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--minimal-infos", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.torch_threads)
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )

    vec = RustOrbitWarsVecEnvV3(
        num_envs=args.num_envs,
        num_players=args.players,
        opponent_fn=args.opponent,
        seed=args.seed,
        auto_reset=True,
        minimal_infos=args.minimal_infos,
    )
    policy = OrbitWarsTransformerPolicyV3(
        observation_space=vec.observation_space,
        action_space=vec.action_space,
        lr_schedule=lambda _: 0.0,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.layers,
        dropout=0.0,
    ).to(device)
    policy.eval()

    obs = vec.reset()
    timings = {
        "obs_to_tensor": 0.0,
        "policy_forward": 0.0,
        "action_to_numpy": 0.0,
        "step_async": 0.0,
        "step_wait": 0.0,
    }

    with torch.inference_mode():
        for _ in range(5):
            obs_tensor = torch.as_tensor(obs, device=device)
            actions, _, _ = policy(obs_tensor, deterministic=args.deterministic)
            action_np = actions.detach().cpu().numpy().reshape(args.num_envs, V3_MAX_NORMAL_PLANETS, 3)
            vec.step_async(action_np.astype(np.float32, copy=False))
            obs, _, _, _ = vec.step_wait()
        sync(device)

        for _ in range(args.steps):
            t0 = time.perf_counter()
            obs_tensor = torch.as_tensor(obs, device=device)
            sync(device)
            timings["obs_to_tensor"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            actions, _, _ = policy(obs_tensor, deterministic=args.deterministic)
            sync(device)
            timings["policy_forward"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            action_np = actions.detach().cpu().numpy().reshape(args.num_envs, V3_MAX_NORMAL_PLANETS, 3)
            sync(device)
            timings["action_to_numpy"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            vec.step_async(action_np.astype(np.float32, copy=False))
            timings["step_async"] += time.perf_counter() - t0

            t0 = time.perf_counter()
            obs, _, _, _ = vec.step_wait()
            timings["step_wait"] += time.perf_counter() - t0

    total = sum(timings.values())
    fps = args.num_envs * args.steps / total if total > 0 else 0.0
    print(
        f"v3_rollout,envs={args.num_envs},players={args.players},steps={args.steps},"
        f"device={device.type},opponent={args.opponent},fps={fps:.0f},batch_ms={total * 1000.0 / args.steps:.3f}"
    )
    for key, value in timings.items():
        pct = 100.0 * value / total if total > 0 else 0.0
        print(f"{key},seconds={value:.6f},pct={pct:.1f},per_step_ms={value * 1000.0 / args.steps:.3f}")


if __name__ == "__main__":
    main()
