#!/usr/bin/env python3
"""Agent x board-feature affinity probe.

For a range of seeds we (1) extract ground-truth board features from the Rust
engine — including the home-planet structure the clustering omitted (is the
home static or rotating, its orbital radius, its production) — and (2) measure
each producer variant's 4p win-rate when seated against three base `producer`
opponents on that board. We then report, per variant, which feature axis most
separates wins from losses and how clean that separation is.

Because boards are 4-fold rotationally symmetric, every seat's home shares the
same production / radius / orbital-radius / rotation-status, so those are
well-defined board-level features.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import orbit_wars_rs as ow

CENTER = 50.0
SUN_RADIUS = 10.0
ROTATION_RADIUS_LIMIT = 50.0

TEST_VARIANTS = [
    "producer_conservative",
    "producer_swarm",
    "producer_landgrab",
    "producer_fortress",
    "producer_aggressive_economist",
    "producer_economist",
]
FEATURES = [
    "home_rotating", "home_orbital_radius", "home_production", "home_radius",
    "angular_velocity", "num_planets", "total_prod", "rotating_frac",
    "nearest_neutral_dist", "home_enemy_dist", "sun_blocked_frac",
    "mean_neutral_ships",
]


def _orbital_radius(ix, iy):
    return math.hypot(ix - CENTER, iy - CENTER)


def _is_rotating(p):
    return _orbital_radius(p[7], p[8]) + p[4] < ROTATION_RADIUS_LIMIT


def _sun_blocked(hx, hy, tx, ty):
    # Distance from sun center (CENTER,CENTER) to segment home->target < SUN_RADIUS.
    dx, dy = tx - hx, ty - hy
    seg2 = dx * dx + dy * dy
    if seg2 == 0:
        return False
    t = max(0.0, min(1.0, ((CENTER - hx) * dx + (CENTER - hy) * dy) / seg2))
    cx, cy = hx + t * dx, hy + t * dy
    return math.hypot(cx - CENTER, cy - CENTER) < SUN_RADIUS


def board_features(seed: int) -> dict:
    env = ow.VectorizedOrbitWarsV3(1, 4, seed, False)
    env.reset()
    planets = [list(p) for p in env.debug_get_planets(0)]
    av = float(env.debug_angular_velocity(0)) if hasattr(env, "debug_angular_velocity") else 0.0
    home = next(p for p in planets if int(p[1]) == 0)
    other_homes = [p for p in planets if int(p[1]) not in (-1, 0)]
    neutrals = [p for p in planets if int(p[1]) == -1]
    hx, hy = home[2], home[3]
    n_dists = sorted(math.hypot(p[2] - hx, p[3] - hy) for p in neutrals)
    blocked = [1.0 if _sun_blocked(hx, hy, p[2], p[3]) else 0.0 for p in neutrals]
    return {
        "seed": seed,
        "home_rotating": 1.0 if _is_rotating(home) else 0.0,
        "home_orbital_radius": _orbital_radius(home[7], home[8]),
        "home_production": float(home[6]),
        "home_radius": float(home[4]),
        "angular_velocity": av,
        "num_planets": float(len(planets)),
        "total_prod": float(sum(p[6] for p in planets)),
        "rotating_frac": float(np.mean([1.0 if _is_rotating(p) else 0.0 for p in planets])),
        "nearest_neutral_dist": float(n_dists[0]) if n_dists else 0.0,
        "home_enemy_dist": min((math.hypot(p[2] - hx, p[3] - hy) for p in other_homes), default=0.0),
        "sun_blocked_frac": float(np.mean(blocked)) if blocked else 0.0,
        "mean_neutral_ships": float(np.mean([p[5] for p in neutrals])) if neutrals else 0.0,
    }


def run(seeds: range) -> dict:
    feats = []
    wins = {v: [] for v in TEST_VARIANTS}
    for seed in seeds:
        feats.append(board_features(seed))
        env = ow.VectorizedOrbitWarsV3(1, 4, seed, False)
        env.reset()
        for v in TEST_VARIANTS:
            winner, _s, _sc = env.play_rule_match(0, [v, "producer", "producer", "producer"], 0)
            wins[v].append(1.0 if winner == 0 else 0.0)
        if (seed - seeds.start) % 50 == 0:
            print(f"[affinity] seed {seed} ({seed - seeds.start}/{len(seeds)})", flush=True)

    fmat = {f: np.array([row[f] for row in feats], dtype=float) for f in FEATURES}
    out = {"n_boards": len(feats), "variants": {}}
    for v in TEST_VARIANTS:
        w = np.array(wins[v], dtype=float)
        base = float(w.mean())
        rows = []
        for f in FEATURES:
            x = fmat[f]
            # Correlation (point-biserial == Pearson with binary outcome).
            r = float(np.corrcoef(x, w)[0, 1]) if x.std() > 0 else 0.0
            # Median split effect size: win-rate(high half) - win-rate(low half).
            med = np.median(x)
            hi, lo = x > med, x <= med
            wr_hi = float(w[hi].mean()) if hi.any() else 0.0
            wr_lo = float(w[lo].mean()) if lo.any() else 0.0
            rows.append({"feature": f, "pearson_r": round(r, 3),
                         "wr_low": round(wr_lo, 3), "wr_high": round(wr_hi, 3),
                         "delta": round(wr_hi - wr_lo, 3)})
        rows.sort(key=lambda d: abs(d["delta"]), reverse=True)
        out["variants"][v] = {"win_rate_vs_3producers": round(base, 3), "by_feature": rows}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("-o", "--output", type=Path,
                    default=Path(__file__).resolve().parent / "agent_board_affinity.json")
    args = ap.parse_args()
    res = run(range(args.start, args.start + args.n))
    args.output.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[affinity] {res['n_boards']} boards. Win-rate vs 3x producer + top axis:")
    for v, d in res["variants"].items():
        top = d["by_feature"][0]
        print(f"  {v:>32}  wr={d['win_rate_vs_3producers']:.3f}  "
              f"top_axis={top['feature']} (Δ={top['delta']:+.3f}, r={top['pearson_r']:+.2f})")
    print(f"[affinity] wrote {args.output}")


if __name__ == "__main__":
    main()
