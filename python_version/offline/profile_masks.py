"""Diagnostic: fine-grained breakdown of why recorded moves get masked.

Re-runs the V3.1 inversion (same temporal alignment and angle table as
extract_transitions) but, instead of writing labels, classifies every recorded
move into a detailed reason and reports distributions. Read-only.

    python -m offline.profile_masks --manifest ../archive/offline/manifest.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict

import numpy as np

from offline.replay_codec import (
    ReplayDecoder,
    decode_state_from_obs,
    _angle_diff,
)
from orbit_contract import seat_ordered_planet_indices

BOARD_SIZE = 100.0


def _pct(arr, qs=(50, 90, 99, 100)):
    if not arr:
        return {}
    a = np.asarray(arr, dtype=float)
    return {f"p{q}": round(float(np.percentile(a, q)), 4) for q in qs} | {
        "mean": round(float(a.mean()), 4), "n": int(a.size)
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--angle-tol", type=float, default=0.20)
    ap.add_argument("--ambiguity-margin", type=float, default=0.08)
    ap.add_argument("--exact-eps", type=float, default=0.05)
    ap.add_argument("--ship-rel-tol", type=float, default=0.10)
    ap.add_argument("--ship-abs-tol", type=float, default=1.0)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.manifest, encoding="utf-8") if l.strip()]
    by_file = defaultdict(list)
    for r in rows:
        by_file[r["file"]].append(r)

    decoders: dict[int, ReplayDecoder] = {}

    def get_decoder(na):
        if na not in decoders:
            decoders[na] = ReplayDecoder(
                na, angle_tol=args.angle_tol, ambiguity_margin=args.ambiguity_margin,
                exact_eps=args.exact_eps, ship_rel_tol=args.ship_rel_tol,
                ship_abs_tol=args.ship_abs_tol,
            )
        return decoders[na]

    cat = Counter()
    # distributions
    off_angle_best_d = []        # off-target: nearest target angle error
    ambig_best_d = []            # ambiguous: best angle error (>exact_eps)
    ambig_gap = []               # ambiguous: second_d - best_d
    partial_ratio = []           # partial: recorded_ships / sendall_ships
    insufficient_ships = []      # insufficient: source planet ship count

    for fpath, file_rows in by_file.items():
        na = int(file_rows[0]["num_agents"])
        dec = get_decoder(na)
        seats = [int(r["seat"]) for r in file_rows]
        with open(fpath, encoding="utf-8") as fh:
            replay = json.load(fh)
        steps = replay.get("steps") or []
        for i in range(1, len(steps)):
            global_pre = steps[i - 1][0].get("observation")
            if not global_pre or not global_pre.get("planets"):
                continue
            state = decode_state_from_obs(global_pre, prior_num_agents=na)
            state.num_agents = na
            try:
                dec.load_state(state)
            except Exception:
                continue
            mine_idx, _ = seat_ordered_planet_indices(
                state.planet_rows, state.initial_planet_rows, 0, na, BOARD_SIZE
            )
            # ship lookup by planet id
            ships_by_pid = {int(r[0]): float(r[5]) for r in state.planet_rows}

            for seat in seats:
                if seat >= len(steps[i]):
                    continue
                moves = steps[i][seat].get("action") or []
                if not moves:
                    continue
                mine_idx_s, _ = seat_ordered_planet_indices(
                    state.planet_rows, state.initial_planet_rows, seat, na, BOARD_SIZE
                )
                pid_to_slot = {
                    int(state.planet_rows[idx][0]): slot
                    for slot, idx in enumerate(mine_idx_s[:44])
                }
                table = dec._build_angle_table(seat)
                from_counts = Counter(int(m[0]) for m in moves if m and len(m) >= 3)

                for mv in moves:
                    if not mv or len(mv) < 3:
                        continue
                    from_id = int(mv[0]); rec_angle = float(mv[1]); rec_ships = float(mv[2])
                    cat["recorded"] += 1
                    if from_counts[from_id] > 1:
                        cat["duplicate"] += 1
                        continue
                    if from_id not in pid_to_slot:
                        cat["source_not_in_mine"] += 1
                        continue
                    slot_list = table.get(from_id)
                    if slot_list is None:
                        # source owned but engine offers it no legal target
                        cat["no_target__insufficient"] += 1
                        insufficient_ships.append(ships_by_pid.get(from_id, -1.0))
                        continue
                    best_t, best_d, second_d, best_ships = -1, math.inf, math.inf, 0.0
                    for t, entry in enumerate(slot_list):
                        if entry is None:
                            continue
                        d = _angle_diff(entry[0], rec_angle)
                        if d < best_d:
                            second_d, best_d, best_t, best_ships = best_d, d, t, entry[1]
                        elif d < second_d:
                            second_d = d
                    if best_t < 0 or best_d > args.angle_tol:
                        cat["no_target__off_angle"] += 1
                        off_angle_best_d.append(best_d if math.isfinite(best_d) else args.angle_tol)
                        continue
                    if best_d > args.exact_eps and (second_d - best_d) < args.ambiguity_margin:
                        cat["ambiguous"] += 1
                        ambig_best_d.append(best_d)
                        ambig_gap.append(second_d - best_d if math.isfinite(second_d) else -1)
                        continue
                    ship_tol = max(args.ship_abs_tol, args.ship_rel_tol * best_ships)
                    if abs(rec_ships - best_ships) > ship_tol:
                        cat["partial"] += 1
                        if best_ships > 0:
                            partial_ratio.append(rec_ships / best_ships)
                        continue
                    cat["clean"] += 1

    rec = max(cat["recorded"], 1)
    print("\n=== mask reason breakdown (per recorded move) ===")
    for k in ["clean", "partial", "ambiguous", "no_target__off_angle",
              "no_target__insufficient", "duplicate", "source_not_in_mine"]:
        print(f"  {k:28s} {cat[k]:6d}  {100*cat[k]/rec:5.1f}%")
    print(f"  {'recorded (total)':28s} {cat['recorded']:6d}")

    print("\n=== no_target: off_angle (aimed away from any target) ===")
    print(f"  nearest-target angle error (rad): {_pct(off_angle_best_d)}")
    print("=== no_target: insufficient (source has no legal target) ===")
    if insufficient_ships:
        a = np.asarray(insufficient_ships)
        print(f"  source ship count: min={a.min():.1f} median={np.median(a):.1f} "
              f"max={a.max():.1f}  (<=? cost to launch)")
        print(f"  fraction with <=1 ship: {float((a <= 1).mean()):.2f}")
    print("\n=== ambiguous (best match not exact AND a rival target is close) ===")
    print(f"  best angle error (rad): {_pct(ambig_best_d)}")
    print(f"  gap to 2nd target (rad): {_pct(ambig_gap)}")
    print("\n=== partial (recorded ships vs engine send-all) ===")
    print(f"  recorded/sendall ratio: {_pct(partial_ratio)}")


if __name__ == "__main__":
    main()
