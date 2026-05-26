#!/usr/bin/env python3
"""Build the V3 exact-capture-cost lookup table.

The generated table follows the LUT spec:

    d in 0..139, p in 1..5, b in 0..999
    entry = little-endian (ceil(cost): u16, ceil(threshold): u16)

`b` is the base capture cost bucket, normally target ships + 1.
"""

from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path


EXACT_COST_D = 140
EXACT_COST_P = 5
EXACT_COST_B = 1000
EXACT_COST_ENTRY_BYTES = 4
SHIP_SPEED = 6.0
LOG_1000 = math.log(1000.0)


def fleet_speed(ships: float) -> float:
    ships = max(1.0, float(ships))
    speed = 1.0 + (SHIP_SPEED - 1.0) * (math.log(ships) / LOG_1000) ** 1.5
    return min(max(speed, 1.0), SHIP_SPEED)


def exact_cost_entry(d: int, p: int, b: int) -> tuple[int, int]:
    a = float(p * d)
    base = float(b)

    if base + a / SHIP_SPEED >= 1000.0:
        cost = base + a / SHIP_SPEED
        threshold = 0.0
    else:
        l0 = base + a / SHIP_SPEED
        u0 = min(1000.0, base + a)

        l1 = base + a / fleet_speed(u0)
        u1 = base + a / fleet_speed(l0)

        l2 = base + a / fleet_speed(u1)
        u2 = base + a / fleet_speed(l1)

        cost = u2
        threshold = u2 - l2

    return int(math.ceil(cost)), int(math.ceil(max(0.0, threshold)))


def build_lut() -> bytes:
    out = bytearray(EXACT_COST_D * EXACT_COST_P * EXACT_COST_B * EXACT_COST_ENTRY_BYTES)
    offset = 0
    for d in range(EXACT_COST_D):
        for p in range(1, EXACT_COST_P + 1):
            for b in range(EXACT_COST_B):
                cost, threshold = exact_cost_entry(d, p, b)
                struct.pack_into("<HH", out, offset, cost, threshold)
                offset += EXACT_COST_ENTRY_BYTES
    return bytes(out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("src") / "exact_cost_lut.bin",
        help="Output path for the generated LUT binary.",
    )
    args = parser.parse_args()

    blob = build_lut()
    expected = EXACT_COST_D * EXACT_COST_P * EXACT_COST_B * EXACT_COST_ENTRY_BYTES
    if len(blob) != expected:
        raise RuntimeError(f"bad LUT size: got {len(blob)}, expected {expected}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(blob)
    print(f"wrote {args.out} ({len(blob):,} bytes)")
    for sample in [(0, 1, 0), (12, 3, 25), (75, 5, 400), (139, 5, 999)]:
        print(f"{sample}: cost,threshold={exact_cost_entry(*sample)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
