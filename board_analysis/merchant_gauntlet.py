#!/usr/bin/env python3
"""Resumable merchant gauntlet — find where our agent is exploitable.

Plays our candidate (default ``search_producer_lite``) head-to-head (2p) against
a diverse opponent pool across a spread of boards, and reports win-rate sliced
by opponent AND by board type (median splits on num_planets / total_prod). The
point is to surface (opponent, board-type) cells where the candidate is WEAK —
the board-type "merchants" that exploit a particular board axis.

Designed for a flaky environment that reclaims its container on inactivity:
every game is appended to a checkpoint TSV immediately, so a restart loses
nothing and re-running resumes. Each invocation runs at most ``--chunk`` new
games then prints the cumulative summary, so work always fits in one window.

Usage:  python3 merchant_gauntlet.py [--chunk 80] [--boards 40] [--cand search_producer_lite]
Env:    SEARCH_MODE=action is set automatically for the search candidate.
"""
from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

os.environ.setdefault("SEARCH_MODE", "action")

import orbit_wars_rs as ow  # noqa: E402

from agent_board_affinity import board_features  # noqa: E402

OPPONENTS = [
    "producer", "penguin", "bleed_03h", "pressure",
    "producer_swarm", "producer_conservative", "producer_aggressive_economist",
    "producer_fortress", "producer_landgrab",
]
PROG = Path(__file__).resolve().parent / "merchant_gauntlet_progress.tsv"


def board_buckets(n_boards: int) -> dict:
    """Median-split each board on num_planets and total_prod -> {seed: (np_hi, tp_hi)}."""
    feats = {s: board_features(s) for s in range(n_boards)}
    np_med = sorted(f["num_planets"] for f in feats.values())[n_boards // 2]
    tp_med = sorted(f["total_prod"] for f in feats.values())[n_boards // 2]
    return {s: (feats[s]["num_planets"] > np_med, feats[s]["total_prod"] > tp_med)
            for s in range(n_boards)}, np_med, tp_med


def load_done() -> set:
    done = set()
    if PROG.exists():
        for ln in PROG.read_text().splitlines():
            p = ln.split("\t")
            if len(p) >= 3:
                done.add((int(p[0]), p[1], int(p[2])))
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chunk", type=int, default=80, help="max new games this run")
    ap.add_argument("--boards", type=int, default=40)
    ap.add_argument("--cand", default="search_producer_lite")
    ap.add_argument("--opponents", default=None,
                    help="comma-separated subset to focus on (default: full pool)")
    args = ap.parse_args()

    global OPPONENTS
    if args.opponents:
        OPPONENTS = args.opponents.split(",")

    buckets, np_med, tp_med = board_buckets(args.boards)
    # all jobs: (board, opponent, seat_order) — order 0: cand seat0; order 1: cand seat1
    jobs = [(b, o, order) for b in range(args.boards) for o in OPPONENTS for order in (0, 1)]
    random.Random(12345).shuffle(jobs)
    done = load_done()
    todo = [j for j in jobs if (j[0], j[1], j[2]) not in done]

    env = ow.VectorizedOrbitWarsV3(args.boards, 2, 0, False)
    env.reset()
    ran = 0
    with PROG.open("a", buffering=1) as f:
        for (b, opp, order) in todo:
            if ran >= args.chunk:
                break
            seats = [args.cand, opp] if order == 0 else [opp, args.cand]
            winner, _, _ = env.play_rule_match(b, seats, 0)
            cand_won = 1 if winner == (0 if order == 0 else 1) else 0
            f.write(f"{b}\t{opp}\t{order}\t{cand_won}\n")
            ran += 1

    # ---- cumulative summary ----
    rows = [ln.split("\t") for ln in PROG.read_text().splitlines() if ln.count("\t") == 3]
    tot = len(rows)
    print(f"=== MERCHANT GAUNTLET ({args.cand}) — {tot}/{len(jobs)} games "
          f"(+{ran} this run), 2p win-rate ===")
    if not tot:
        return
    overall = sum(int(r[3]) for r in rows) / tot
    print(f"overall: {overall:.3f}")

    # by opponent
    print("\nby opponent:")
    for o in OPPONENTS:
        rs = [r for r in rows if r[1] == o]
        if rs:
            wr = sum(int(r[3]) for r in rs) / len(rs)
            flag = "  <-- WEAK" if wr < 0.55 else ""
            print(f"  {o:32} {wr:.3f}  (n={len(rs)}){flag}")

    # by (opponent x board-type) — the merchant cells
    print(f"\nby opponent x board-type  [np_med={np_med:.0f} tp_med={tp_med:.0f}]:")
    print(f"  {'opponent':32} {'np_lo':>6} {'np_hi':>6} {'tp_lo':>6} {'tp_hi':>6}")
    for o in OPPONENTS:
        cells = {}
        for axis, idx in (("np", 0), ("tp", 1)):
            for hi in (False, True):
                rs = [r for r in rows if r[1] == o and buckets[int(r[0])][idx] == hi]
                cells[(axis, hi)] = (sum(int(r[3]) for r in rs) / len(rs)) if rs else float("nan")
        def fmt(v):
            return f"{v:.2f}" if v == v else "  - "
        print(f"  {o:32} {fmt(cells[('np',False)]):>6} {fmt(cells[('np',True)]):>6} "
              f"{fmt(cells[('tp',False)]):>6} {fmt(cells[('tp',True)]):>6}")


if __name__ == "__main__":
    main()
