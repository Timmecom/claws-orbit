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
    BOARD_SIZE, CENTER, SUN_RADIUS, ROTATION_RADIUS_LIMIT, SHIP_SPEED,
    MAX_SIM_TURNS, SEAT_ORDER,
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
# Fleet ETA + target-type inference (engine-faithful forward simulation)
# ---------------------------------------------------------------------------
# This mirrors python_version/orbit_wars.py and rule-agents/lib/physics.py: a
# fleet is stepped one tick at a time and tested for a swept-pair collision
# against every planet, where ROTATING planets also move that tick. This is the
# accurate replacement for the old static ray-cast, which missed rotating
# targets (the agent aims at the planet's *future* position).

def fleet_speed(ships: float, max_speed: float = SHIP_SPEED) -> float:
    """Per-turn board-unit speed, matching the engine formula exactly."""
    s = max(1.0, float(ships))
    speed = 1.0 + (max_speed - 1.0) * ((math.log(s) / math.log(1000.0)) ** 1.5)
    return max(1.0, min(max_speed, speed))


def _swept_pair_hit(ax, ay, bx, by, p0x, p0y, p1x, p1y, r) -> bool:
    """True iff a point moving a->b collides with a circle of radius r moving
    p0->p1 over the same unit time interval (continuous collision)."""
    d0x, d0y = ax - p0x, ay - p0y
    dvx = (bx - ax) - (p1x - p0x)
    dvy = (by - ay) - (p1y - p0y)
    a = dvx * dvx + dvy * dvy
    b = 2.0 * (d0x * dvx + d0y * dvy)
    c = d0x * d0x + d0y * d0y - r * r
    if a < 1e-12:
        return c <= 0.0
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return False
    sq = math.sqrt(disc)
    t1 = (-b - sq) / (2.0 * a)
    t2 = (-b + sq) / (2.0 * a)
    return t2 >= 0.0 and t1 <= 1.0


def _point_seg_dist_sq(px, py, ax, ay, bx, by) -> float:
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom == 0.0:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    cx, cy = ax + t * dx, ay + t * dy
    return (px - cx) ** 2 + (py - cy) ** 2


def planet_motion(planets: Iterable[Planet], angular_velocity: float):
    """Precompute per-planet rotation params for one step.

    Returns a list of (planet, orbiting, base_angle, orbit_radius). Comets are
    treated as static at their current position: their future path is hidden
    from agents, so this is the best agent-observable approximation (any residual
    miss from comet-seeking fleets is the small unavoidable gap).
    """
    out = []
    rotating = angular_velocity != 0.0
    for p in planets:
        r = math.hypot(p.x - CENTER, p.y - CENTER)
        orbiting = rotating and (not p.is_comet) and (r + p.radius < ROTATION_RADIUS_LIMIT)
        base = math.atan2(p.y - CENTER, p.x - CENTER) if orbiting else 0.0
        out.append((p, orbiting, base, r))
    return out


def infer_target(
    fleet: Fleet,
    planets: Iterable[Planet],
    angular_velocity: float,
    motion=None,
    max_turns: int = MAX_SIM_TURNS,
) -> tuple[Planet | None, float, str]:
    """Forward-simulate ``fleet`` and return the first planet it hits.

    Returns (target_planet | None, eta_turns, hit_kind) where hit_kind is one of
    "planet", "bounds", "sun", "horizon". Pass a precomputed ``motion`` (from
    :func:`planet_motion`) to avoid recomputing it per fleet on the same step.
    """
    if motion is None:
        motion = planet_motion(planets, angular_velocity)
    speed = fleet_speed(fleet.ships)
    step_dx = math.cos(fleet.angle) * speed
    step_dy = math.sin(fleet.angle) * speed
    x, y = float(fleet.x), float(fleet.y)
    sun_r_sq = SUN_RADIUS * SUN_RADIUS

    for turn in range(1, max_turns + 1):
        ox, oy = x, y
        x += step_dx
        y += step_dy
        dt0 = turn - 1
        # planets first, so a fast fleet that would overshoot bounds/sun still
        # gets credit for a planet it crosses (same ordering as the engine)
        for p, orbiting, base, r in motion:
            if orbiting:
                a0 = base + angular_velocity * dt0
                a1 = base + angular_velocity * turn
                p0x, p0y = CENTER + r * math.cos(a0), CENTER + r * math.sin(a0)
                p1x, p1y = CENTER + r * math.cos(a1), CENTER + r * math.sin(a1)
            else:
                p0x = p1x = p.x
                p0y = p1y = p.y
            if _swept_pair_hit(ox, oy, x, y, p0x, p0y, p1x, p1y, p.radius):
                return p, float(turn), "planet"
        if not (0.0 <= x <= BOARD_SIZE and 0.0 <= y <= BOARD_SIZE):
            return None, float(turn), "bounds"
        if _point_seg_dist_sq(CENTER, CENTER, ox, oy, x, y) < sun_r_sq:
            return None, float(turn), "sun"
    return None, float(max_turns), "horizon"


def target_type(fleet_owner: int, target: Planet | None) -> str | None:
    """Classify a fleet/action destination relative to the launching owner."""
    if target is None:
        return None
    if target.owner == fleet_owner:
        return TARGET_OWN
    if target.owner == NEUTRAL_OWNER:
        return TARGET_NEUTRAL
    return TARGET_ENEMY
