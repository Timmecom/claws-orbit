#!/usr/bin/env python3
"""Regression check: replay prior-WIN cases under the current env config.

Reads the baseline merchant_gauntlet checkpoint, takes the games lite WON, and
replays each under whatever SEARCH_* config is in the environment (e.g. with
SEARCH_XCAND set). Reports how many wins are kept vs regressed. Chunked +
checkpointed so it survives container reclaims.

Usage: SEARCH_XCAND=... python3 replay_regression.py [--chunk 60]
"""
from __future__ import annotations
import argparse, os
from pathlib import Path
os.environ.setdefault("SEARCH_MODE", "action")
import orbit_wars_rs as ow  # noqa: E402

HERE = Path(__file__).resolve().parent
BASE = HERE / "merchant_gauntlet_progress.tsv"
OUT = HERE / "replay_regression_progress.tsv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=60)
    args = ap.parse_args()
    tag = os.environ.get("SEARCH_XCAND", "") or "BASELINE"

    wins = [(int(b), o, int(order)) for b, o, order, w
            in (l.split("\t") for l in BASE.read_text().splitlines() if l.count("\t") == 3)
            if w == "1"]
    done = set()
    if OUT.exists():
        for l in OUT.read_text().splitlines():
            p = l.split("\t")
            if len(p) >= 3:
                done.add((int(p[0]), p[1], int(p[2])))
    todo = [j for j in wins if (j[0], j[1], j[2]) not in done]

    env = ow.VectorizedOrbitWarsV3(40, 2, 0, False)
    env.reset()
    ran = 0
    with OUT.open("a", buffering=1) as f:
        for (b, opp, order) in todo:
            if ran >= args.chunk:
                break
            seats = ["search_producer_lite", opp] if order == 0 else [opp, "search_producer_lite"]
            w, _, _ = env.play_rule_match(b, seats, 0)
            cw = 1 if w == (0 if order == 0 else 1) else 0
            f.write(f"{b}\t{opp}\t{order}\t{cw}\n")
            ran += 1

    rows = [l.split("\t") for l in OUT.read_text().splitlines() if l.count("\t") == 3]
    kept = sum(int(r[3]) for r in rows)
    regressed = [(int(r[0]), r[1]) for r in rows if r[3] == "0"]
    print(f"[{tag}] regression replay: {len(rows)}/{len(wins)} prior-wins replayed (+{ran})")
    print(f"  kept as win: {kept}/{len(rows)}   REGRESSED: {len(regressed)}")
    if regressed:
        print("  regressed cases:", regressed)


if __name__ == "__main__":
    main()
