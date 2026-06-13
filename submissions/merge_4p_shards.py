#!/usr/bin/env python3
"""Sum raw 4p ranking shards (from rank_producers.py --num-shards N) into the
final 4p section of producer_ranking.json. The per-candidate wins/rounds/ships
tallies are additive across disjoint group shards, so summing is exact."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rank_producers import DEFAULT_OUTPUT, finalize_4p


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", nargs="+", type=Path, help="Raw shard JSON files.")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT,
                        help=f"Combined ranking file to update (default {DEFAULT_OUTPUT}).")
    args = parser.parse_args()

    shards = [json.loads(p.read_text(encoding="utf-8")) for p in args.shards]
    variants = shards[0]["variants"]
    expected = shards[0].get("num_shards", len(shards))
    seen = sorted(s.get("shard", -1) for s in shards)
    if len(shards) != expected or seen != list(range(expected)):
        raise SystemExit(
            f"Expected shards 0..{expected - 1}, got {seen}. Refusing to merge a "
            f"partial set (would undercount)."
        )

    wins = {v: 0 for v in variants}
    rounds = {v: 0 for v in variants}
    ships = {v: 0.0 for v in variants}
    total_matches = 0
    for s in shards:
        if s["variants"] != variants:
            raise SystemExit("Shards disagree on the variant list.")
        for v in variants:
            wins[v] += s["wins"].get(v, 0)
            rounds[v] += s["rounds"].get(v, 0)
            ships[v] += s["ships_sum"].get(v, 0.0)
        total_matches += s.get("n_matches", 0)

    result = finalize_4p(variants, wins, rounds, ships)
    result["games_per_group_per_seating"] = shards[0].get("games_per_group_per_seating")
    result["seed_base"] = shards[0].get("seed_base")
    result["n_matches"] = total_matches
    result["num_shards"] = expected

    combined: dict = {}
    if args.output.exists():
        combined = json.loads(args.output.read_text(encoding="utf-8"))
    by_players = combined.get("by_players", {})
    by_players["4"] = result
    combined["by_players"] = by_players
    combined["top4_4p"] = result["top4"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(combined, indent=2), encoding="utf-8")

    print(f"[merge] {total_matches} matches across {expected} shards")
    print(f"[merge] 4p ranking (strongest first):")
    for v in result["ranking"]:
        print(f"  {v:>32}  wr={result['win_rate'][v]:.3f}  avg_ships={result['avg_ships'][v]:.0f}")
    print(f"[merge] top4 = {result['top4']}")
    print(f"[merge] wrote {args.output}")


if __name__ == "__main__":
    main()
