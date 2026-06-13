#!/usr/bin/env python3
"""Measure a single challenger's 4p tournament win-rate.

A challenger's score in the 4p free-for-all round-robin is exactly its win-rate
over every field-group it appears in (challenger + 3 field opponents), across
boards x the 6 fair circular seatings. This harness computes precisely that,
but only enumerates groups that CONTAIN the challenger (the rest don't affect
its score), so it's far cheaper than the full round-robin.

Quick mode (--max-groups / small --games) gives a fast, comparable signal for
tuning; the full verdict is --games 100 over all groups.
"""
from __future__ import annotations

import argparse
import json
import random
from itertools import combinations, permutations
from pathlib import Path

import orbit_wars_rs as ow

FIELD = [
    "producer", "producer_blitz", "producer_longview", "producer_swarm",
    "producer_fortress", "producer_conservative", "producer_wide",
    "producer_vulture", "producer_landgrab", "producer_economist",
    "producer_defensive_economist", "producer_aggressive_economist",
]


def fair_seatings(group):
    head, tail = group[0], list(group[1:])
    return [[head, *rest] for rest in permutations(tail)]


def run(challenger, field, games, max_groups, sample_seed, shard, num_shards):
    env = ow.VectorizedOrbitWarsV3(games, 4, 0, False)
    env.reset()
    opp_triples = [list(t) for t in combinations(field, 3)]
    if max_groups and max_groups < len(opp_triples):
        rng = random.Random(sample_seed)
        opp_triples = rng.sample(opp_triples, max_groups)
    opp_triples = [t for i, t in enumerate(opp_triples) if i % num_shards == shard]

    wins = 0
    rounds = 0
    ships_for = 0.0
    for gi, triple in enumerate(opp_triples):
        group = [challenger, *triple]
        for seating in fair_seatings(group):
            ch_seat = seating.index(challenger)
            for board in range(games):
                winner, _steps, scores = env.play_rule_match(board, seating, 0)
                rounds += 1
                if ch_seat < len(scores):
                    ships_for += float(scores[ch_seat])
                if winner == ch_seat:
                    wins += 1
        if (gi + 1) % 10 == 0:
            print(f"[eval s{shard}] {gi + 1}/{len(opp_triples)} triples, "
                  f"wr={wins / max(rounds,1):.3f}", flush=True)

    return {
        "challenger": challenger, "games": games, "n_triples": len(opp_triples),
        "shard": shard, "num_shards": num_shards,
        "wins": wins, "rounds": rounds, "ships_sum": round(ships_for, 1),
        "win_rate": round(wins / rounds, 4) if rounds else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("challenger")
    ap.add_argument("--games", type=int, default=5, help="Boards per seating (full verdict: 100).")
    ap.add_argument("--max-groups", type=int, default=0, help="Sample this many opponent triples (0=all).")
    ap.add_argument("--sample-seed", type=int, default=1)
    ap.add_argument("--field", nargs="*", default=None, help="Override field (challenger excluded automatically).")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("-o", "--output", type=Path, default=None)
    args = ap.parse_args()

    field = [v for v in (args.field or FIELD) if v != args.challenger]
    res = run(args.challenger, field, args.games, args.max_groups,
              args.sample_seed, args.shard, args.num_shards)
    if args.output:
        args.output.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[eval] {args.challenger}: win_rate={res['win_rate']:.4f} "
          f"({res['wins']}/{res['rounds']} rounds, {res['n_triples']} triples, games={res['games']})")


if __name__ == "__main__":
    main()
