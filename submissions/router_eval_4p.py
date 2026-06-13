#!/usr/bin/env python3
"""Evaluate a per-board rollout-router as a 4p challenger.

Selection (deployable, no oracle): for each board, simulate every toolbox
variant against a proxy field (3x base producer) from the live board and route
to the variant that wins (ties broken by ships). The chosen variant is thus a
function of the board only. We then score the router exactly like any
challenger: its win-rate over field-groups x boards x the 6 fair seatings.

For reference we also report:
  * best fixed single variant (same contexts),
  * the oracle (best variant per *context*, an unreachable upper bound).
"""
from __future__ import annotations
import argparse, random
from itertools import combinations, permutations
import orbit_wars_rs as ow

FIELD = ["producer","producer_blitz","producer_longview","producer_swarm",
         "producer_fortress","producer_conservative","producer_wide","producer_vulture",
         "producer_landgrab","producer_economist","producer_defensive_economist",
         "producer_aggressive_economist"]
TOOLBOX = ["producer_apex","producer_landgrab","producer_conservative",
           "producer_fortress","producer_swarm","producer_aggressive_economist"]
PROXY = ["producer","producer","producer"]


def fair_seatings(group):
    head, tail = group[0], list(group[1:])
    return [[head, *rest] for rest in permutations(tail)]


def precompute_vstar(env, games, toolbox):
    """vstar[b] = toolbox variant that best beats 3x producer on board b."""
    vstar = []
    for b in range(games):
        best_v, best_key = toolbox[0], (-1, -1.0)
        for v in toolbox:
            w, _s, sc = env.play_rule_match(b, [v, *PROXY], 0)
            key = (1 if w == 0 else 0, float(sc[0]) if sc else 0.0)
            if key > best_key:
                best_key, best_v = key, v
        vstar.append(best_v)
    return vstar


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--max-groups", type=int, default=60)
    ap.add_argument("--sample-seed", type=int, default=1)
    args = ap.parse_args()

    env = ow.VectorizedOrbitWarsV3(args.games, 4, 0, False); env.reset()
    triples = [list(t) for t in combinations(FIELD, 3)]
    if args.max_groups and args.max_groups < len(triples):
        triples = random.Random(args.sample_seed).sample(triples, args.max_groups)

    vstar = precompute_vstar(env, args.games, TOOLBOX)
    from collections import Counter
    print(f"[router] vstar mix over {args.games} boards: {dict(Counter(vstar))}", flush=True)

    rounds = 0
    router_w = 0
    fixed_w = {v: 0 for v in TOOLBOX}
    oracle_w = 0
    for triple in triples:
        for perm in permutations(triple):
            # challenger always seat 0 here; opponents permuted (6 arrangements).
            for b in range(args.games):
                rounds += 1
                # router
                w, _s, _sc = env.play_rule_match(b, [vstar[b], *perm], 0)
                if w == 0: router_w += 1
                # fixed variants + oracle on the same context
                any_win = False
                for v in TOOLBOX:
                    wv, _s2, _sc2 = env.play_rule_match(b, [v, *perm], 0)
                    if wv == 0:
                        fixed_w[v] += 1; any_win = True
                if any_win: oracle_w += 1

    print(f"\n[router] rounds={rounds}")
    print(f"[router] ROUTER (sim-vs-producer) win-rate = {router_w/rounds:.4f}")
    best_fixed = max(fixed_w, key=lambda v: fixed_w[v])
    print(f"[router] best fixed single            = {best_fixed} {fixed_w[best_fixed]/rounds:.4f}")
    print(f"[router] ORACLE (best per context)    = {oracle_w/rounds:.4f}")
    for v in TOOLBOX:
        print(f"    fixed {v:>32} {fixed_w[v]/rounds:.4f}")


if __name__ == "__main__":
    main()
