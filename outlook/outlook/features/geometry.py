"""Board geometry helpers: seat assignment, rotating/static classification,
and the approximate fleet ETA + target-type ray-cast.

All inputs are in the canonical player-0 frame (see data/replays.py). Conventions
verified empirically against real episodes:
    quadrant = (y >= CENTER -> "B" else "T") + (x >= CENTER -> "R" else "L")
    player 0 always starts in BR.
"""

from __future__ import annotations

import math
from typing import Iterable

from ..config import (
    CENTER, ROTATION_RADIUS_LIMIT, SHIP_SPEED, SEAT_ORDER,
    TARGET_OWN, TARGET_NEUTRAL, TARGET_ENEMY, NEUTRAL_OWNER,
)
from ..data.replays import Fleet, Planet, Replay


# ---------------------------------------------------------------------------
# Quadrants & seat assignment
# ---------------------------------------------------------------------------
def quadrant_of(x: float, y: float) -> str:
    """Map a board position to one of BR/TR/BL/TL (player-0 frame convention)."""
    vert = "B" if y >= CENTER else "T"
    horiz = "R" if x >= CENTER else "L"
    return vert + horiz


def assign_seats(replay: Replay) -> list[int]:
    """Return owner ids ordered by SEAT_ORDER quadrants.

    The home quadrant of each seat is read from the earliest step where players
    own their start planet (step 0). Returns a list whose index is the seat slot
    (0=BR, 1=TR, 2=BL, 3=TL for 4p; the present subset for 2p) and whose value is
    the raw owner id occupying that slot.
    """
    # find each owner's home quadrant from the first step that has owned planets
    home: dict[int, str] = {}
    for step in replay.steps:
        for p in step.planets:
            if p.owner >= 0 and p.owner not in home:
                home[p.owner] = quadrant_of(p.x, p.y)
        if len(home) >= replay.num_agents:
            break
    quad_to_owner = {q: o for o, q in home.items()}
    return [quad_to_owner[q] for q in SEAT_ORDER if q in quad_to_owner]


# ---------------------------------------------------------------------------
# Rotating vs static planets
# ---------------------------------------------------------------------------
def orbital_radius(p: Planet) -> float:
    return math.hypot(p.x - CENTER, p.y - CENTER)


def is_rotating(p: Planet) -> bool:
    """A (non-comet) planet rotates iff orbital_radius + radius < ROTATION_RADIUS_LIMIT.

    Orbital radius is invariant under rotation about the sun, so any step's
    position gives the same answer. Comets follow elliptical paths, not rotation,
    so they are never "rotating" in this sense.
    """
    if p.is_comet:
        return False
    return orbital_radius(p) + p.radius < ROTATION_RADIUS_LIMIT


# ---------------------------------------------------------------------------
# Fleet ETA + target-type inference (approximate, per design decision)
# ---------------------------------------------------------------------------
def fleet_speed(ships: float) -> float:
    """Fleet speed per turn = min(ships, SHIP_SPEED); >=1 (a fleet always moves)."""
    return max(1.0, min(float(ships), SHIP_SPEED))


def infer_target(fleet: Fleet, planets: Iterable[Planet]) -> tuple[Planet | None, float, float]:
    """Approximate the destination planet of a fleet heading along its angle.

    We cast a ray from the fleet position along ``angle`` and pick the planet the
    ray actually enters (perpendicular distance from planet center to the ray <=
    planet radius) with the smallest forward distance. Planet motion is ignored
    (top players don't fire wildly; current positions are a good approximation).

    Returns (target_planet | None, eta_turns, forward_distance). If no planet is
    hit (e.g. fired into empty space / out of bounds), returns (None, inf, inf).
    """
    dx, dy = math.cos(fleet.angle), math.sin(fleet.angle)
    best: tuple[Planet | None, float, float] = (None, math.inf, math.inf)
    speed = fleet_speed(fleet.ships)
    for p in planets:
        # vector from fleet to planet center, projected onto heading
        px, py = p.x - fleet.x, p.y - fleet.y
        proj = px * dx + py * dy            # forward distance along the ray
        if proj <= 0:
            continue                         # planet is behind the fleet
        # perpendicular distance from planet center to the ray
        perp = math.hypot(px - proj * dx, py - proj * dy)
        if perp <= p.radius and proj < best[2]:
            best = (p, proj / speed, proj)
    return best


def target_type(fleet_owner: int, target: Planet | None) -> str | None:
    """Classify a fleet/action destination relative to the launching owner."""
    if target is None:
        return None
    if target.owner == fleet_owner:
        return TARGET_OWN
    if target.owner == NEUTRAL_OWNER:
        return TARGET_NEUTRAL
    return TARGET_ENEMY
