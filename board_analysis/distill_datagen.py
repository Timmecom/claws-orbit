#!/usr/bin/env python3
"""Distillation data generation — harvest the teacher's style decisions.

Runs `search_producer_full` (the strong slow teacher) as seat 0 in a spread of
2p and 4p games vs diverse opponent fields, with SEARCH_LOG=1 so each decision
emits an `[apick] ... chosen=<style> <features>` line on stderr. Run this with
stderr redirected to the dataset file:

    SEARCH_MODE=action SEARCH_LOG=1 python3 distill_datagen.py --chunk 30 2>> distill_dataset.tsv

Resumable: completed (pc, board, field) games are recorded in
distill_datagen_progress.txt and skipped on re-run, so container reclaims only
cost the in-flight game. Each invocation runs at most --chunk new games.
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path
os.environ.setdefault("SEARCH_MODE", "action")
os.environ.setdefault("SEARCH_LOG", "1")
import orbit_wars_rs as ow  # noqa: E402

HERE = Path(__file__).resolve().parent
PROG = HERE / "distill_datagen_progress.txt"

TEACHER = "search_producer_full"
FIELDS_4P = [
    ("p_pe_bl", ["producer", "penguin", "bleed_03h"]),
    ("pe_bl_pr", ["penguin", "bleed_03h", "pressure"]),
    ("3producer", ["producer", "producer", "producer"]),
    ("3penguin", ["penguin", "penguin", "penguin"]),
    ("merch", ["producer_swarm", "producer_landgrab", "producer_fortress"]),
]
OPPS_2P = ["producer", "penguin", "bleed_03h", "pressure",
           "producer_swarm", "producer_landgrab", "producer_fortress"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=30)
    ap.add_argument("--boards", type=int, default=20)
    args = ap.parse_args()

    jobs = []
    for b in range(args.boards):
        for fid, field in FIELDS_4P:
            jobs.append((4, b, fid, field))
        for opp in OPPS_2P:
            jobs.append((2, b, opp, [opp]))

    done = set()
    if PROG.exists():
        for ln in PROG.read_text().splitlines():
            p = ln.split("\t")
            if len(p) >= 3:
                done.add((int(p[0]), int(p[1]), p[2]))
    todo = [j for j in jobs if (j[0], j[1], j[2]) not in done]

    env4 = ow.VectorizedOrbitWarsV3(args.boards, 4, 0, False); env4.reset()
    env2 = ow.VectorizedOrbitWarsV3(args.boards, 2, 0, False); env2.reset()
    ran = 0
    with PROG.open("a", buffering=1) as prog:
        for (pc, b, fid, field) in todo:
            if ran >= args.chunk:
                break
            env = env4 if pc == 4 else env2
            env.play_rule_match(b, [TEACHER] + field, 0)  # [apick] rows -> stderr
            prog.write(f"{pc}\t{b}\t{fid}\n")
            ran += 1
    # status to stdout (dataset rows are on stderr)
    print(f"[datagen] ran {ran} games this chunk; {len(done)+ran}/{len(jobs)} total",
          file=sys.stdout, flush=True)


if __name__ == "__main__":
    main()
