#!/usr/bin/env python3
"""Quick 4p win-rate comparison of search_producer leaf-eval configs.

Mirrors eval_challenger_4p.py's metric (challenger win-rate in a 4p FFA vs a
strong producer field, over fair circular seatings) but loops over several
SEARCH_* configs in ONE process so we can A/B the new heu leaf against the
margin baseline on an identical board/seating set.

Usage:
    python cmp_leaf.py --games 3 --max-groups 6
    python cmp_leaf.py --configs heu_look10,heu_look6 --games 8 --max-groups 4
"""
from __future__ import annotations

import argparse
import os
import random
import time
from itertools import combinations, permutations

import orbit_wars_rs as ow

FIELD = [
    "producer", "producer_swarm", "producer_conservative",
    "producer_aggressive_economist", "producer_landgrab", "producer_blitz",
]

# (label, env overrides) — margin look50 is the baseline; rest are heu short-look.
CONFIGS = {
    "margin_look50": {"SEARCH_LEAF": "margin", "SEARCH_LOOK": "50"},
    "heu_look10": {"SEARCH_LEAF": "heu", "SEARCH_LOOK": "10"},
    "heu_look6": {"SEARCH_LEAF": "heu", "SEARCH_LOOK": "6"},
    "heu_look3": {"SEARCH_LEAF": "heu", "SEARCH_LOOK": "3"},
}


def fair_seatings(group):
    head, tail = group[0], list(group[1:])
    return [[head, *rest] for rest in permutations(tail)]


def run_config(env, triples, games, label, overrides):
    os.environ["SEARCH_MODE"] = "action"
    os.environ["SEARCH_ACAND"] = "lite"
    os.environ.pop("SEARCH_LEAF", None)
    os.environ.pop("SEARCH_LOOK", None)
    for k, v in overrides.items():
        os.environ[k] = v
    wins = rounds = 0
    t0 = time.time()
    for triple in triples:
        group = ["search_producer", *triple]
        for seating in fair_seatings(group):
            ch_seat = seating.index("search_producer")
            for board in range(games):
                winner, _steps, _scores = env.play_rule_match(board, seating, 0)
                rounds += 1
                if winner == ch_seat:
                    wins += 1
    dt = time.time() - t0
    wr = wins / rounds if rounds else 0.0
    print(f"  {label:14s} wr={wr:.4f} ({wins}/{rounds})  {dt:6.1f}s "
          f"({dt/max(rounds,1)*1000:5.0f} ms/game)", flush=True)
    return wr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--max-groups", type=int, default=6)
    ap.add_argument("--sample-seed", type=int, default=1)
    ap.add_argument("--configs", default=None, help="Comma list; default all.")
    args = ap.parse_args()

    labels = args.configs.split(",") if args.configs else list(CONFIGS)
    env = ow.VectorizedOrbitWarsV3(args.games, 4, 0, False)
    env.reset()
    triples = [list(t) for t in combinations(FIELD, 3)]
    if args.max_groups and args.max_groups < len(triples):
        triples = random.Random(args.sample_seed).sample(triples, args.max_groups)
    n_games = len(triples) * 6 * args.games
    print(f"[cmp_leaf] {len(triples)} triples x 6 seatings x {args.games} boards "
          f"= {n_games} games/config", flush=True)
    for label in labels:
        run_config(env, triples, args.games, label, CONFIGS[label])


if __name__ == "__main__":
    main()
