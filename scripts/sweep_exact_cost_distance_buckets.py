#!/usr/bin/env python3
"""Sweep fractional distances against integer LUT bucket strategies."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Callable

from build_exact_cost_lut import EXACT_COST_B, EXACT_COST_D, EXACT_COST_P, SHIP_SPEED, exact_cost_entry, fleet_speed


Strategy = Callable[[float], int]


def exact_cost_float(d: float, p: int, b: int) -> tuple[float, float]:
    a = float(p) * float(d)
    base = float(b)

    if base + a / SHIP_SPEED >= 1000.0:
        return base + a / SHIP_SPEED, 0.0

    l0 = base + a / SHIP_SPEED
    u0 = min(1000.0, base + a)

    l1 = base + a / fleet_speed(u0)
    u1 = base + a / fleet_speed(l0)

    l2 = base + a / fleet_speed(u1)
    u2 = base + a / fleet_speed(l1)

    return u2, max(0.0, u2 - l2)


def bucket_floor(d: float) -> int:
    return math.floor(d)


def bucket_round(d: float) -> int:
    return math.floor(d + 0.5)


def bucket_ceil(d: float) -> int:
    return math.ceil(d)


STRATEGIES: dict[str, Strategy] = {
    "floor": bucket_floor,
    "round": bucket_round,
    "ceil": bucket_ceil,
}


def clamp_distance_bucket(d: int) -> int:
    return min(max(d, 0), EXACT_COST_D - 1)


def update_worst(worst: list[dict], case: dict, limit: int) -> None:
    worst.append(case)
    worst.sort(key=lambda item: (abs(item["ceil_delta"]), abs(item["raw_delta"])), reverse=True)
    del worst[limit:]


def sweep(fraction_steps: int, b_step: int, worst_limit: int) -> dict:
    if fraction_steps < 2:
        raise ValueError("fraction_steps must be at least 2")
    if b_step < 1:
        raise ValueError("b_step must be at least 1")

    stats = {
        name: {
            "count": 0,
            "exact_ceil_matches": 0,
            "under_count": 0,
            "over_count": 0,
            "sum_abs_ceil_delta": 0,
            "max_abs_ceil_delta": 0,
            "sum_abs_raw_delta": 0.0,
            "max_abs_raw_delta": 0.0,
            "worst": [],
        }
        for name in STRATEGIES
    }

    b_values = list(range(0, EXACT_COST_B, b_step))
    if b_values[-1] != EXACT_COST_B - 1:
        b_values.append(EXACT_COST_B - 1)

    fractions = [i / fraction_steps for i in range(1, fraction_steps)]
    for whole_d in range(EXACT_COST_D):
        for frac in fractions:
            d = whole_d + frac
            if d > EXACT_COST_D - 1:
                continue
            for p in range(1, EXACT_COST_P + 1):
                for b in b_values:
                    exact_cost, exact_threshold = exact_cost_float(d, p, b)
                    exact_ceil = math.ceil(exact_cost)
                    for name, bucket_fn in STRATEGIES.items():
                        bucket = clamp_distance_bucket(bucket_fn(d))
                        lut_cost, lut_threshold = exact_cost_entry(bucket, p, b)
                        ceil_delta = lut_cost - exact_ceil
                        raw_delta = float(lut_cost) - exact_cost
                        s = stats[name]
                        s["count"] += 1
                        if ceil_delta == 0:
                            s["exact_ceil_matches"] += 1
                        elif ceil_delta < 0:
                            s["under_count"] += 1
                        else:
                            s["over_count"] += 1
                        abs_ceil_delta = abs(ceil_delta)
                        abs_raw_delta = abs(raw_delta)
                        s["sum_abs_ceil_delta"] += abs_ceil_delta
                        s["sum_abs_raw_delta"] += abs_raw_delta
                        s["max_abs_ceil_delta"] = max(s["max_abs_ceil_delta"], abs_ceil_delta)
                        s["max_abs_raw_delta"] = max(s["max_abs_raw_delta"], abs_raw_delta)
                        if abs_ceil_delta >= s["max_abs_ceil_delta"]:
                            update_worst(
                                s["worst"],
                                {
                                    "d": round(d, 6),
                                    "bucket": bucket,
                                    "p": p,
                                    "b": b,
                                    "exact_cost": round(exact_cost, 6),
                                    "exact_ceil": exact_ceil,
                                    "exact_threshold": round(exact_threshold, 6),
                                    "lut_cost": lut_cost,
                                    "lut_threshold": lut_threshold,
                                    "ceil_delta": ceil_delta,
                                    "raw_delta": round(raw_delta, 6),
                                },
                                worst_limit,
                            )

    summary = {}
    for name, s in stats.items():
        count = s["count"]
        summary[name] = {
            "count": count,
            "exact_ceil_matches": s["exact_ceil_matches"],
            "match_rate": s["exact_ceil_matches"] / count if count else 0.0,
            "under_count": s["under_count"],
            "over_count": s["over_count"],
            "mean_abs_ceil_delta": s["sum_abs_ceil_delta"] / count if count else 0.0,
            "max_abs_ceil_delta": s["max_abs_ceil_delta"],
            "mean_abs_raw_delta": s["sum_abs_raw_delta"] / count if count else 0.0,
            "max_abs_raw_delta": s["max_abs_raw_delta"],
            "worst": s["worst"],
        }

    ranking = sorted(
        summary,
        key=lambda name: (
            summary[name]["mean_abs_ceil_delta"],
            summary[name]["under_count"],
            -summary[name]["match_rate"],
        ),
    )

    return {
        "metadata": {
            "distance_range": [0, EXACT_COST_D - 1],
            "production_range": [1, EXACT_COST_P],
            "base_cost_range": [0, EXACT_COST_B - 1],
            "fraction_steps": fraction_steps,
            "fractions_tested_per_integer": fraction_steps - 1,
            "base_cost_step": b_step,
            "base_cost_values": len(b_values),
            "formula": "LUT spec continuous-distance formula",
        },
        "ranking": ranking,
        "strategies": summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fraction-steps", type=int, default=20)
    parser.add_argument("--b-step", type=int, default=5)
    parser.add_argument("--worst-limit", type=int, default=60)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("tools") / "exact_cost_distance_sweep.json",
    )
    args = parser.parse_args()

    report = sweep(args.fraction_steps, args.b_step, args.worst_limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(f"wrote {args.out}")
    for name in report["ranking"]:
        s = report["strategies"][name]
        print(
            f"{name}: match={s['match_rate']:.4%} "
            f"mean_abs_ceil_delta={s['mean_abs_ceil_delta']:.4f} "
            f"under={s['under_count']} over={s['over_count']} "
            f"max_abs_ceil_delta={s['max_abs_ceil_delta']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
