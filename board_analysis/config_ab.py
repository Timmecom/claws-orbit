#!/usr/bin/env python3
"""Paired A/B for search_producer_lite configs.

For every (board, opponent, seat-order) job we play the SAME match under each
named config (the config is just a set of SEARCH_* env vars, read fresh by the
Rust agent each turn), so the comparison is perfectly paired — board/opponent
variance cancels. Results are appended per (job, config) to a checkpoint TSV so
the run is resumable in a flaky/reclaimed container; re-running resumes and
prints the cumulative per-config win-rates.

Usage:  python3 config_ab.py [--chunk 120] [--boards 16]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import orbit_wars_rs as ow

OPPONENTS = [
    "producer", "penguin", "bleed_03h", "pressure",
    "producer_swarm", "producer_conservative", "producer_aggressive_economist",
    "producer_fortress", "producer_landgrab",
]

# name -> SEARCH_* overrides applied before each match. "base" = shipped lite.
CONFIGS: dict[str, dict[str, str]] = {
    "base":   {"SEARCH_LOOK": "40"},
    "look90": {"SEARCH_LOOK": "90"},
}

PROG = Path(__file__).resolve().parent / "config_ab_progress.tsv"
CAND = "search_producer_lite"


def load_done() -> set:
    done = set()
    if PROG.exists():
        for ln in PROG.read_text().splitlines():
            p = ln.split("\t")
            if len(p) >= 5:
                done.add((int(p[0]), p[1], int(p[2]), p[3]))
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chunk", type=int, default=120, help="max new matches this run")
    ap.add_argument("--boards", type=int, default=16)
    args = ap.parse_args()

    os.environ["SEARCH_MODE"] = "action"
    os.environ["SEARCH_ACAND"] = "lite"

    jobs = [(b, o, order, cfg)
            for b in range(args.boards)
            for o in OPPONENTS
            for order in (0, 1)
            for cfg in CONFIGS]
    done = load_done()
    todo = [j for j in jobs if (j[0], j[1], j[2], j[3]) not in done]

    env = ow.VectorizedOrbitWarsV3(args.boards, 2, 0, False)
    env.reset()
    ran = 0
    with PROG.open("a", buffering=1) as f:
        for (b, opp, order, cfg) in todo:
            if ran >= args.chunk:
                break
            for k, v in CONFIGS[cfg].items():
                os.environ[k] = v
            seats = [CAND, opp] if order == 0 else [opp, CAND]
            winner, _, _ = env.play_rule_match(b, seats, 0)
            cand_won = 1 if winner == (0 if order == 0 else 1) else 0
            f.write(f"{b}\t{opp}\t{order}\t{cfg}\t{cand_won}\n")
            ran += 1

    rows = [ln.split("\t") for ln in PROG.read_text().splitlines() if ln.count("\t") == 4]
    tot = len(rows)
    print(f"=== CONFIG A/B ({CAND}) — {tot}/{len(jobs)} matches (+{ran} this run) ===")
    if not tot:
        return
    # paired overall win-rate per config (only count jobs all configs have, for fairness)
    by_cfg: dict[str, list[int]] = {c: [] for c in CONFIGS}
    for r in rows:
        if r[3] in by_cfg:
            by_cfg[r[3]].append(int(r[4]))
    print("\noverall win-rate by config:")
    for c in CONFIGS:
        v = by_cfg[c]
        if v:
            print(f"  {c:8} {sum(v)/len(v):.3f}  (n={len(v)})")
    # per-opponent, per config
    print("\nby opponent (win-rate):")
    hdr = "  " + f"{'opponent':32}" + "".join(f"{c:>8}" for c in CONFIGS)
    print(hdr)
    for o in OPPONENTS:
        line = f"  {o:32}"
        for c in CONFIGS:
            rs = [int(r[4]) for r in rows if r[1] == o and r[3] == c]
            line += f"{(sum(rs)/len(rs)):>8.2f}" if rs else f"{'-':>8}"
        print(line)


if __name__ == "__main__":
    main()
