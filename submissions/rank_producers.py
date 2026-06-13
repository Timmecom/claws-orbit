#!/usr/bin/env python3
"""submissions/rank_producers.py — Offline strength ranking of the producer
rule-agent variants, used to seed the king-of-the-hill lookahead submission.

The idea (see submissions/_main_template_tournament.py) needs a *prior* on how
strong each producer variant is, so the runtime tournament knows which order to
bring challengers in. This script computes that prior with NO neural network,
NO RL, NO learned policy — purely the deterministic rule engine.

For every unordered pair of variants we play `--games` boards, BOTH seat
orderings on each board (so seat advantage cancels), running each match to the
end with `orbit_wars_rs.VectorizedOrbitWarsV3.play_rule_match`. We tally a win
score of `wins + 0.5*ties` per variant, rank strongest→weakest, and also fit a
small logistic (Bradley-Terry) rating for context.

Output: submissions/producer_ranking.json — the ordered variant list that the
packager bakes into the bundle.

Usage:
    python submissions/rank_producers.py                     # 2p, 10 boards/pair
    python submissions/rank_producers.py --games 20 --players 2
    python submissions/rank_producers.py --players 4 --seed-base 1000
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from itertools import combinations
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_VERSION_DIR = REPO_ROOT / "python_version"
if str(PYTHON_VERSION_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_VERSION_DIR))

# The seven producer variants registered in src/rule_agents/mod.rs.
PRODUCER_VARIANTS = [
    "producer",
    "producer_blitz",
    "producer_longview",
    "producer_swarm",
    "producer_fortress",
    "producer_conservative",
    "producer_wide",
]

DEFAULT_OUTPUT = REPO_ROOT / "submissions" / "producer_ranking.json"


def _import_engine():
    try:
        import orbit_wars_rs  # noqa: F401

        return orbit_wars_rs
    except ImportError:
        # Fall back to the repo's bootstrap, which finds/builds the wheel.
        from orbit_wars_rs_bootstrap import ensure_orbit_wars_rs

        return ensure_orbit_wars_rs()


def fit_bradley_terry(
    variants: list[str], pair_wins: dict[tuple[str, str], list[float]]
) -> dict[str, float]:
    """Lightweight logistic strength fit. pair_wins[(a, b)] = [score_a, games].

    Returns an Elo-scaled rating per variant (mean-centred at 1500)."""
    idx = {v: i for i, v in enumerate(variants)}
    theta = [0.0] * len(variants)
    for _ in range(200):
        grad = [0.0] * len(variants)
        hess = [1e-6] * len(variants)  # tiny ridge for stability
        for (a, b), (score_a, games) in pair_wins.items():
            if games <= 0:
                continue
            i, j = idx[a], idx[b]
            diff = theta[i] - theta[j]
            p = 1.0 / (1.0 + math.exp(-diff)) if diff >= 0 else math.exp(diff) / (1.0 + math.exp(diff))
            resid = score_a - games * p
            curv = max(games * p * (1.0 - p), 1e-9)
            grad[i] += resid
            grad[j] -= resid
            hess[i] += curv
            hess[j] += curv
        max_step = 0.0
        for k in range(len(variants)):
            step = grad[k] / hess[k]
            theta[k] += step
            max_step = max(max_step, abs(step))
        mean = sum(theta) / len(theta)
        theta = [t - mean for t in theta]
        if max_step < 1e-9:
            break
    scale = 400.0 / math.log(10.0)
    return {v: 1500.0 + theta[idx[v]] * scale for v in variants}


def run_ranking(
    variants: list[str], games: int, players: int, seed_base: int
) -> dict:
    engine = _import_engine()
    env = engine.VectorizedOrbitWarsV3(games, players, seed_base, False)
    env.reset()

    win_score = {v: 0.0 for v in variants}      # wins + 0.5*ties
    decisive = {v: 0 for v in variants}          # outright wins
    total_games = {v: 0 for v in variants}
    pair_wins: dict[tuple[str, str], list[float]] = {}
    matrix: dict[str, dict[str, dict[str, int]]] = {
        a: {b: {"win": 0, "loss": 0, "tie": 0} for b in variants if b != a}
        for a in variants
    }

    t0 = time.time()
    n_matches = 0
    for a, b in combinations(variants, 2):
        score_a = 0.0
        for board in range(games):
            # Play both seat orderings on this board so seat advantage cancels.
            for first, second in ((a, b), (b, a)):
                winner, _steps, _scores = env.play_rule_match(board, [first, second], 0)
                total_games[first] += 1
                total_games[second] += 1
                if winner == 0:
                    win_score[first] += 1.0
                    decisive[first] += 1
                    matrix[first][second]["win"] += 1
                    matrix[second][first]["loss"] += 1
                    if first == a:
                        score_a += 1.0
                elif winner == 1:
                    win_score[second] += 1.0
                    decisive[second] += 1
                    matrix[second][first]["win"] += 1
                    matrix[first][second]["loss"] += 1
                    if second == a:
                        score_a += 1.0
                else:
                    win_score[first] += 0.5
                    win_score[second] += 0.5
                    matrix[first][second]["tie"] += 1
                    matrix[second][first]["tie"] += 1
                    score_a += 0.5
                n_matches += 1
        pair_wins[(a, b)] = [score_a, float(2 * games)]
        print(
            f"[rank] {a:>22} vs {b:<22}  a_score={score_a:5.1f}/{2*games}",
            flush=True,
        )

    ratings = fit_bradley_terry(variants, pair_wins)
    win_rate = {
        v: (win_score[v] / total_games[v] if total_games[v] else 0.0) for v in variants
    }
    # Rank by win-rate, breaking ties with the Bradley-Terry rating.
    ranking = sorted(
        variants, key=lambda v: (win_rate[v], ratings[v]), reverse=True
    )

    elapsed = time.time() - t0
    print(f"[rank] {n_matches} matches in {elapsed:.1f}s", flush=True)
    return {
        "variants": variants,
        "players": players,
        "games_per_pair_per_orientation": games,
        "seed_base": seed_base,
        "ranking": ranking,
        "win_rate": {v: round(win_rate[v], 4) for v in variants},
        "win_score": {v: win_score[v] for v in variants},
        "decisive_wins": decisive,
        "total_games": total_games,
        "bradley_terry_elo": {v: round(ratings[v], 1) for v in variants},
        "head_to_head": matrix,
        "elapsed_seconds": round(elapsed, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=10,
                        help="Boards per pair per seat orientation (default 10).")
    parser.add_argument("--players", type=int, default=2, choices=(2, 4),
                        help="Player count for the ranking matches (default 2).")
    parser.add_argument("--seed-base", type=int, default=0,
                        help="Base RNG seed for board generation (default 0).")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT,
                        help=f"Output JSON path (default {DEFAULT_OUTPUT}).")
    parser.add_argument("--variants", nargs="*", default=None,
                        help="Override the variant list (default: all 7 producers).")
    args = parser.parse_args()

    variants = args.variants or list(PRODUCER_VARIANTS)
    result = run_ranking(variants, args.games, args.players, args.seed_base)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\n[rank] ranking (strongest first): {result['ranking']}")
    print("[rank] win-rate / elo:")
    for v in result["ranking"]:
        print(f"  {v:>22}  wr={result['win_rate'][v]:.3f}  elo={result['bradley_terry_elo'][v]:.0f}")
    print(f"[rank] wrote {args.output}")


if __name__ == "__main__":
    main()
