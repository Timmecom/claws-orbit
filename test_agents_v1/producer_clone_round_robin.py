from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from arena_core import _run_game_chunk, summarize_head_to_head


AGENTS = [
    "rust_rule:bleed_03h",
    "rust_rule:producer",
    "rust_rule:producer_blitz",
    "rust_rule:producer_longview",
    "rust_rule:producer_swarm",
    "rust_rule:producer_fortress",
    "rust_rule:producer_conservative",
    "rust_rule:producer_wide",
]

GAMES_PER_MATCHUP = 500
PARALLEL_ENVS = 500
SEED_BASE = 0


def label(spec: str) -> str:
    return spec.removeprefix("rust_rule:")


def run_matchup(a: str, b: str, matchup_index: int) -> dict:
    half = GAMES_PER_MATCHUP // 2
    remainder = GAMES_PER_MATCHUP - half
    seed = SEED_BASE + matchup_index * 10_000
    cache = {}

    first = _run_game_chunk(
        game_specs=[[a, b] for _ in range(half)],
        role_maps=[["A", "B"] for _ in range(half)],
        deterministic=True,
        seed=seed,
        competitor_cache=cache,
    )
    second = _run_game_chunk(
        game_specs=[[b, a] for _ in range(remainder)],
        role_maps=[["B", "A"] for _ in range(remainder)],
        deterministic=True,
        seed=seed + half,
        competitor_cache=cache,
    )
    results = first + second
    wins_a, wins_b, ties = summarize_head_to_head(results)
    return {
        "a": label(a),
        "b": label(b),
        "games": len(results),
        "seed_base": seed,
        "a_wins": wins_a,
        "b_wins": wins_b,
        "ties": ties,
        "a_win_rate": wins_a / max(len(results), 1),
        "b_win_rate": wins_b / max(len(results), 1),
    }


def main() -> int:
    started = time.perf_counter()
    standings = {
        label(agent): {
            "match_wins": 0,
            "match_losses": 0,
            "match_ties": 0,
            "game_wins": 0,
            "game_losses": 0,
            "game_ties": 0,
        }
        for agent in AGENTS
    }
    matrix = defaultdict(dict)
    matchups = []
    matchup_index = 0
    for i, a in enumerate(AGENTS):
        for b in AGENTS[i + 1 :]:
            matchup_index += 1
            result = run_matchup(a, b, matchup_index)
            matchups.append(result)
            la = result["a"]
            lb = result["b"]
            matrix[la][lb] = {
                "wins": result["a_wins"],
                "losses": result["b_wins"],
                "ties": result["ties"],
            }
            matrix[lb][la] = {
                "wins": result["b_wins"],
                "losses": result["a_wins"],
                "ties": result["ties"],
            }
            standings[la]["game_wins"] += result["a_wins"]
            standings[la]["game_losses"] += result["b_wins"]
            standings[la]["game_ties"] += result["ties"]
            standings[lb]["game_wins"] += result["b_wins"]
            standings[lb]["game_losses"] += result["a_wins"]
            standings[lb]["game_ties"] += result["ties"]
            if result["a_wins"] > result["b_wins"]:
                standings[la]["match_wins"] += 1
                standings[lb]["match_losses"] += 1
            elif result["b_wins"] > result["a_wins"]:
                standings[lb]["match_wins"] += 1
                standings[la]["match_losses"] += 1
            else:
                standings[la]["match_ties"] += 1
                standings[lb]["match_ties"] += 1
            print(
                f"{matchup_index:02d}/28 {la} vs {lb}: "
                f"{result['a_wins']}-{result['b_wins']}-{result['ties']}",
                flush=True,
            )

    ordered = sorted(
        standings.items(),
        key=lambda item: (
            item[1]["match_wins"],
            item[1]["game_wins"] - item[1]["game_losses"],
            item[1]["game_wins"],
        ),
        reverse=True,
    )
    elapsed = time.perf_counter() - started
    payload = {
        "created_at": datetime.now(UTC).isoformat(),
        "agents": [label(agent) for agent in AGENTS],
        "games_per_matchup": GAMES_PER_MATCHUP,
        "parallel_envs": PARALLEL_ENVS,
        "seed_base": SEED_BASE,
        "elapsed_seconds": elapsed,
        "standings": dict(standings),
        "ordered": [{"agent": agent, **stats} for agent, stats in ordered],
        "matchups": matchups,
        "matrix": {k: dict(v) for k, v in matrix.items()},
    }
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"producer_clone_round_robin_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nStandings")
    for rank, (agent, stats) in enumerate(ordered, start=1):
        diff = stats["game_wins"] - stats["game_losses"]
        print(
            f"{rank:2d}. {agent:24s} "
            f"matches={stats['match_wins']}-{stats['match_losses']}-{stats['match_ties']} "
            f"games={stats['game_wins']}-{stats['game_losses']}-{stats['game_ties']} "
            f"diff={diff:+d}"
        )
    print(f"\nWrote {out_path}")
    print(f"Elapsed {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
