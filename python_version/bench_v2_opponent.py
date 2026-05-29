"""Read-only micro-benchmark: V2 opponent inference paths.

Compares three ways of running the SAME loaded V2 PPO model, to quantify the
expected speedup of the planned V2AsV3Opponent change BEFORE touching any code:

  A) current     : model.predict(flat, deterministic=True)            (fp32, SB3 wrapper)
  B) fast-fp32    : inference_mode + policy.get_distribution().mode()  (fp32, lean path)
  C) fast-bf16    : same as B but wrapped in _maybe_autocast (bf16)    (matches V3.1 opponents)

Variant C is exactly the inference path SB3OpponentV3_1 uses. This script does
NOT modify any production code; it only imports and times existing pieces.

Usage:
  python bench_v2_opponent.py [CHECKPOINT.zip] [--batches 256,1024,4096] [--iters 50] [--warmup 10]
"""
import argparse
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")

from orbit_env_v3 import (
    V2AsV3Opponent,
    V2_OBS_DIM,
    V2_MAX_PLANETS,
    _maybe_autocast,
)

DEFAULT_CKPT = "../checkpoints_for_training/smoke5__11.zip"


def make_obs(batch: int, seed: int = 0) -> np.ndarray:
    """Synthetic obs batch of the correct shape/dtype for forward-pass timing.

    Values are random-normal; this is fine for timing the transformer forward
    (work is value-independent) and adequate for an fp32-vs-bf16 agreement check.
    """
    rng = np.random.default_rng(seed)
    return rng.standard_normal((batch, V2_OBS_DIM)).astype(np.float32)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


# --- the three inference variants, all on the same loaded model -------------

def run_current(model, flat_np):
    actions, _ = model.predict(flat_np, deterministic=True)
    return np.asarray(actions, dtype=np.int64)


def run_fast_fp32(model, flat_t):
    with torch.inference_mode():
        dist = model.policy.get_distribution(flat_t)
        actions = dist.mode()
    return actions.detach().cpu().numpy().astype(np.int64)


def run_fast_bf16(model, flat_t, device):
    with torch.inference_mode():
        with _maybe_autocast(device):
            dist = model.policy.get_distribution(flat_t)
            actions = dist.mode()
    return actions.detach().cpu().numpy().astype(np.int64)


def time_variant(fn, device, iters, warmup):
    for _ in range(warmup):
        fn()
    sync(device)
    samples = []
    for _ in range(iters):
        sync(device)
        t0 = time.perf_counter()
        fn()
        sync(device)
        samples.append((time.perf_counter() - t0) * 1000.0)  # ms
    samples = np.array(samples)
    return {
        "mean": float(samples.mean()),
        "median": float(np.median(samples)),
        "p90": float(np.percentile(samples, 90)),
        "min": float(samples.min()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?", default=DEFAULT_CKPT)
    ap.add_argument("--batches", default="256,1024,4096",
                    help="comma list of flat batch sizes (num_envs*num_opps)")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args()

    batches = [int(b) for b in args.batches.split(",")]

    opp = V2AsV3Opponent(args.checkpoint)
    # Trigger the lazy load via the real code path.
    opp._predict_v2(np.zeros((1, V2_OBS_DIM), dtype=np.float32))
    model = opp._model
    device = next(model.policy.parameters()).device

    print(f"checkpoint   : {args.checkpoint}")
    print(f"model device : {device}")
    print(f"obs dim      : {V2_OBS_DIM}   action dims: {V2_MAX_PLANETS*3}")
    print(f"iters={args.iters}  warmup={args.warmup}")
    print("=" * 78)

    for batch in batches:
        flat_np = make_obs(batch, seed=batch)
        flat_t = torch.from_numpy(flat_np).to(device, non_blocking=True)

        # Correctness / agreement on identical input.
        a_cur = run_current(model, flat_np)
        a_f32 = run_fast_fp32(model, flat_t)
        a_bf16 = run_fast_bf16(model, flat_t, device)
        agree_f32 = float((a_cur == a_f32).mean()) * 100.0
        agree_bf16 = float((a_cur == a_bf16).mean()) * 100.0

        r_cur = time_variant(lambda: run_current(model, flat_np), device, args.iters, args.warmup)
        r_f32 = time_variant(lambda: run_fast_fp32(model, flat_t), device, args.iters, args.warmup)
        r_bf16 = time_variant(lambda: run_fast_bf16(model, flat_t, device), device, args.iters, args.warmup)

        base = r_cur["median"]
        print(f"\n--- flat batch = {batch} ---")
        print(f"{'variant':<14}{'median ms':>11}{'mean ms':>10}{'p90 ms':>9}{'speedup':>9}   action-agreement vs current")
        print(f"{'A current':<14}{r_cur['median']:>11.3f}{r_cur['mean']:>10.3f}{r_cur['p90']:>9.3f}{1.0:>8.2f}x   (baseline)")
        print(f"{'B fast-fp32':<14}{r_f32['median']:>11.3f}{r_f32['mean']:>10.3f}{r_f32['p90']:>9.3f}{base/r_f32['median']:>8.2f}x   {agree_f32:6.2f}% elementwise")
        print(f"{'C fast-bf16':<14}{r_bf16['median']:>11.3f}{r_bf16['mean']:>10.3f}{r_bf16['p90']:>9.3f}{base/r_bf16['median']:>8.2f}x   {agree_bf16:6.2f}% elementwise")

    print("\nNote: variant C (fast-bf16) is the exact inference path SB3OpponentV3_1 uses.")
    print("Agreement is elementwise over the MultiDiscrete action vector (44*3 dims).")


if __name__ == "__main__":
    main()
