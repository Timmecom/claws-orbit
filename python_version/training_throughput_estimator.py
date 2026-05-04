#!/usr/bin/env python3
"""
training_throughput_estimator.py

Estimate OrbitWars PPO training throughput from measured benchmark constants.

Defaults are based on the user's RTX 4060 + i7-13650HX benchmark:
  4p transfer roundtrip batch=384: 1.121 ms
  2p transfer roundtrip batch=128: 0.397 ms
  SB3 opponent CPU: 31.267 ms @ batch=128, 90.725 ms @ batch=384
  SB3 opponent CUDA: 5.066 ms @ batch=128, 5.969 ms @ batch=384
  VecEnv + single SB3 opponent CPU: 35.492 ms (2p), 103.202 ms (4p)
  VecEnv + single SB3 opponent CUDA: 9.098 ms (2p), 19.202 ms (4p)

The model separates:
  per-env-step batch time ~= non_opponent_vecenv_ms
                           + checkpoint_opponent_pool_ms
                           + rule_opponent_ms
                           + learner_forward_ms

The key pool estimate is:
  checkpoint_pool_ms ~= expected_active_models * fixed_call_overhead_ms
                        + per_observation_ms * checkpoint_observations

Why expected_active_models?
  If K promoted checkpoint models are active and M checkpoint observations are
  uniformly assigned among them, expected active models is:
      K * (1 - (1 - 1/K)^M)
  This captures the CUDA fragmentation cost: many tiny model calls pay the fixed
  overhead many times.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class LinearLatency:
    intercept_ms: float
    slope_ms_per_obs: float

    def __call__(self, batch: float) -> float:
        return self.intercept_ms + self.slope_ms_per_obs * batch


def fit_latency(batch_a: float, ms_a: float, batch_b: float, ms_b: float) -> LinearLatency:
    if batch_a == batch_b:
        raise ValueError("Need two different batch sizes to fit a line")
    slope = (ms_b - ms_a) / (batch_b - batch_a)
    intercept = ms_a - slope * batch_a
    return LinearLatency(intercept_ms=intercept, slope_ms_per_obs=slope)


def expected_active_models(k: int, observations: float) -> float:
    if k <= 0 or observations <= 0:
        return 0.0
    if k == 1:
        return 1.0
    # Numerically stable approximation for large observations.
    return k * (1.0 - math.exp(observations * math.log1p(-1.0 / k)))


def parse_k_values(raw: str, opps_len: int) -> list[int]:
    values: list[int] = []
    for part in raw.split(","):
        part = part.strip().lower()
        if not part:
            continue
        if part in {"all", "full"}:
            values.append(opps_len)
        else:
            values.append(int(part))
    # Preserve order but remove duplicates.
    seen = set()
    out = []
    for v in values:
        v = max(1, min(v, opps_len))
        if v not in seen:
            out.append(v)
            seen.add(v)
    return out


def default_promoted_weight(num_players: int) -> float:
    # Based on the uploaded local script: 2p phase uses 0.80, 4p phase uses 0.85.
    return 0.80 if num_players == 2 else 0.85


def default_rule_weight(num_players: int) -> float:
    # Based on the uploaded local script: 2p phase uses 0.20, 4p phase uses 0.15.
    return 0.20 if num_players == 2 else 0.15


def get_single_vecenv_ms(device: str, num_players: int, args: argparse.Namespace) -> float:
    device = device.lower()
    if num_players == 2:
        return args.vecenv_cpu_2p_ms if device == "cpu" else args.vecenv_cuda_2p_ms
    if num_players == 4:
        return args.vecenv_cpu_4p_ms if device == "cpu" else args.vecenv_cuda_4p_ms
    raise ValueError("Defaults only know num_players=2 or 4; pass --non-opp-ms explicitly for other cases")


def estimate(args: argparse.Namespace) -> None:
    opponent_device = args.opponent_device.lower()
    if opponent_device not in {"cpu", "cuda"}:
        raise ValueError("--opponent-device must be 'cpu' or 'cuda' for estimation")

    promoted_weight = args.promoted_weight
    if promoted_weight is None:
        promoted_weight = default_promoted_weight(args.num_players)

    rule_weight = args.rule_weight
    if rule_weight is None:
        rule_weight = default_rule_weight(args.num_players)

    cpu_lat = fit_latency(args.fit_batch_a, args.cpu_ms_a, args.fit_batch_b, args.cpu_ms_b)
    cuda_lat = fit_latency(args.fit_batch_a, args.cuda_ms_a, args.fit_batch_b, args.cuda_ms_b)
    opp_lat = cpu_lat if opponent_device == "cpu" else cuda_lat

    learner_lat = cuda_lat if args.learner_device == "cuda" else cpu_lat

    opponent_obs_per_step = args.num_envs * max(args.num_players - 1, 1)
    checkpoint_obs_per_step = opponent_obs_per_step * promoted_weight
    rule_obs_per_step = opponent_obs_per_step * rule_weight
    rollout_transitions = args.num_envs * args.n_steps
    minibatches_per_epoch = rollout_transitions / args.batch_size
    optimizer_updates = args.n_epochs * minibatches_per_epoch

    single_raw_opp_ms = opp_lat(opponent_obs_per_step)
    if args.non_opp_ms is None:
        single_vecenv_ms = get_single_vecenv_ms(opponent_device, args.num_players, args)
        # The measured VecEnv number contains one full-batch SB3 opponent call.
        non_opp_ms = max(0.0, single_vecenv_ms - single_raw_opp_ms)
    else:
        non_opp_ms = args.non_opp_ms

    if args.scale_non_opp_with_envs:
        non_opp_ms *= args.num_envs / 128.0

    learner_forward_ms = args.learner_forward_ms
    if learner_forward_ms is None:
        learner_forward_ms = learner_lat(args.num_envs)

    k_values = parse_k_values(args.active_opps_k, args.opps_len)

    print("=== Inputs ===")
    print(f"num_envs={args.num_envs}  num_players={args.num_players}  n_steps={args.n_steps}")
    print(f"rollout_transitions={rollout_transitions:,}")
    print(f"batch_size={args.batch_size}  n_epochs={args.n_epochs}  optimizer_updates={optimizer_updates:.1f}")
    print(f"learner_device={args.learner_device}  opponent_device={opponent_device}")
    print(f"opps_len={args.opps_len}  promoted_weight={promoted_weight:.3f}  rule_weight={rule_weight:.3f}")
    print(f"opponent_obs_per_step={opponent_obs_per_step:.1f}")
    print(f"checkpoint_obs_per_step={checkpoint_obs_per_step:.1f}  rule_obs_per_step={rule_obs_per_step:.1f}")
    print()

    print("=== Fitted opponent latency model ===")
    print(f"CPU:  ms(batch) = {cpu_lat.intercept_ms:.3f} + {cpu_lat.slope_ms_per_obs:.6f} * batch")
    print(f"CUDA: ms(batch) = {cuda_lat.intercept_ms:.3f} + {cuda_lat.slope_ms_per_obs:.6f} * batch")
    if opponent_device == "cuda":
        # Solve CPU vs CUDA break-even for a single model call.
        denom = cpu_lat.slope_ms_per_obs - cuda_lat.slope_ms_per_obs
        if denom > 0:
            breakeven = (cuda_lat.intercept_ms - cpu_lat.intercept_ms) / denom
            print(f"single-call CUDA/CPU break-even batch ≈ {breakeven:.1f} observations")
    print()

    print("=== Constants used per env step ===")
    print(f"non_opponent_vecenv_ms={non_opp_ms:.3f}")
    print(f"learner_forward_ms={learner_forward_ms:.3f}")
    print(f"rule_extra_ms={args.rule_extra_ms:.3f}  (user-supplied; default 0, optimistic)")
    print(f"ppo_update_seconds_range={args.update_seconds_min:.1f}..{args.update_seconds_max:.1f}")
    print()

    header = (
        "K_active", "exp_calls", "obs/model", "opp_pool_ms", "batch_ms",
        "rollout_sps", "rollout_s", "train_sps_min", "train_sps_max"
    )
    print("=== Estimates ===")
    print("{:<9} {:>9} {:>10} {:>12} {:>10} {:>12} {:>10} {:>13} {:>13}".format(*header))
    for k in k_values:
        exp_calls = expected_active_models(k, checkpoint_obs_per_step)
        obs_per_model = checkpoint_obs_per_step / k if k else 0.0
        opp_pool_ms = exp_calls * opp_lat.intercept_ms + opp_lat.slope_ms_per_obs * checkpoint_obs_per_step
        batch_ms = non_opp_ms + opp_pool_ms + args.rule_extra_ms + learner_forward_ms
        rollout_sps = args.num_envs / (batch_ms / 1000.0)
        rollout_s = rollout_transitions / rollout_sps
        total_s_fast_update = rollout_s + args.update_seconds_min
        total_s_slow_update = rollout_s + args.update_seconds_max
        train_sps_max = rollout_transitions / total_s_fast_update
        train_sps_min = rollout_transitions / total_s_slow_update
        print(
            f"{k:<9d} {exp_calls:>9.2f} {obs_per_model:>10.2f} {opp_pool_ms:>12.3f} "
            f"{batch_ms:>10.3f} {rollout_sps:>12,.0f} {rollout_s:>10.2f} "
            f"{train_sps_min:>13,.0f} {train_sps_max:>13,.0f}"
        )

    print()
    print("Notes:")
    print("  train_sps_min uses the slower PPO update time; train_sps_max uses the faster PPO update time.")
    print("  If you benchmark PPO update time directly, pass it as --update-seconds-min/--update-seconds-max.")
    print("  If rule agents are expensive, add their measured cost with --rule-extra-ms.")
    print("  For another device, override the fit constants: --cpu-ms-a/b, --cuda-ms-a/b, and VecEnv constants.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Estimate OrbitWars PPO training throughput from benchmark constants")
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--num-players", type=int, default=4, choices=(2, 4))
    p.add_argument("--n-steps", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=8192)
    p.add_argument("--n-epochs", type=int, default=5)
    p.add_argument("--learner-device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--opponent-device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--opps-len", type=int, default=32)
    p.add_argument("--active-opps-k", type=str, default="1,4,8,all",
                   help="Comma list of active promoted checkpoint counts to estimate. Use 'all' for OPPS_len.")
    p.add_argument("--promoted-weight", type=float, default=None,
                   help="Default: 0.80 for 2p, 0.85 for 4p, matching the uploaded script.")
    p.add_argument("--rule-weight", type=float, default=None,
                   help="Default: 0.20 for 2p, 0.15 for 4p, matching the uploaded script.")
    p.add_argument("--rule-extra-ms", type=float, default=0.0,
                   help="Extra per-env-step batch ms for rule-agent opponents. Default 0 = optimistic.")

    # Fit constants from raw SB3 opponent inference benchmark.
    p.add_argument("--fit-batch-a", type=float, default=128.0)
    p.add_argument("--fit-batch-b", type=float, default=384.0)
    p.add_argument("--cpu-ms-a", type=float, default=31.267)
    p.add_argument("--cpu-ms-b", type=float, default=90.725)
    p.add_argument("--cuda-ms-a", type=float, default=5.066)
    p.add_argument("--cuda-ms-b", type=float, default=5.969)

    # End-to-end single SB3 VecEnv constants from bench_devices.py.
    p.add_argument("--vecenv-cpu-2p-ms", type=float, default=35.492)
    p.add_argument("--vecenv-cpu-4p-ms", type=float, default=103.202)
    p.add_argument("--vecenv-cuda-2p-ms", type=float, default=9.098)
    p.add_argument("--vecenv-cuda-4p-ms", type=float, default=19.202)
    p.add_argument("--non-opp-ms", type=float, default=None,
                   help="Override non-opponent VecEnv overhead ms per env step batch.")
    p.add_argument("--scale-non-opp-with-envs", action="store_true",
                   help="Approximate non-opponent overhead scaling by num_envs/128.")

    p.add_argument("--learner-forward-ms", type=float, default=None,
                   help="Override learner policy forward ms per env step batch. Default uses fitted latency at batch=num_envs.")
    p.add_argument("--update-seconds-min", type=float, default=8.0)
    p.add_argument("--update-seconds-max", type=float, default=12.0)
    return p


def main() -> None:
    estimate(build_parser().parse_args())


if __name__ == "__main__":
    main()
