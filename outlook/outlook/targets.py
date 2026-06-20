"""Prediction targets: per-seat net ship/planet/production gain over the horizon.

For decision step ``i`` and horizon ``H`` (=15) the target for each seat is

    (value@(i+H) - value@i) / scale

with values:
    ships      = owned planet ships + owned in-flight fleet ships
    planets    = number of owned planets
    production = sum of owned-planet production

Eliminated seats are handled implicitly: a seat that owns nothing at i+H has
value 0 there, so its net gain is simply negative -- no masking needed.
"""

from __future__ import annotations

from .config import SCALE_SHIPS, SCALE_PLANETS, SCALE_PRODUCTION
from .data.replays import Step

TARGET_KINDS = ("dships", "dplanets", "dprod")
_SCALES = (SCALE_SHIPS, SCALE_PLANETS, SCALE_PRODUCTION)


def seat_totals(step: Step, owner: int) -> tuple[float, float, float]:
    """Return (total_ships, planet_count, production) owned by ``owner``."""
    ships = 0.0
    planets = 0.0
    production = 0.0
    for p in step.planets:
        if p.owner == owner:
            ships += p.ships
            planets += 1.0
            production += p.production
    for f in step.fleets:
        if f.owner == owner:
            ships += f.ships
    return ships, planets, production


def target_vector(step_i: Step, step_h: Step, seats: list[int]) -> list[float]:
    """Scaled [dships, dplanets, dprod] per seat, concatenated in slot order."""
    out: list[float] = []
    for owner in seats:
        now = seat_totals(step_i, owner)
        future = seat_totals(step_h, owner)
        for k in range(3):
            out.append((future[k] - now[k]) / _SCALES[k])
    return out


def target_names(num_seats: int) -> list[str]:
    names: list[str] = []
    for slot in range(num_seats):
        names += [f"s{slot}_{k}" for k in TARGET_KINDS]
    return names
