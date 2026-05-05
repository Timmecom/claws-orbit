from __future__ import annotations

import math

from .quadrants import production_by_quadrant, quadrant
from clawser.clawser.replay.schema import Replay


def fingerprint(replay: Replay) -> list[float]:
    step0 = replay.step_at(0)
    planets = step0.initial_planets or step0.planets
    total_prod = sum(p.production for p in planets)
    by_q = production_by_quadrant(planets)
    starts = [p for p in step0.planets if p.owner >= 0]
    start_q = {q: 0.0 for q in ["Q1", "Q2", "Q3", "Q4"]}
    for planet in starts:
        start_q[quadrant(planet.x, planet.y)] = 1.0
    rotating = [p for p in planets if math.hypot((p.x - (p.init_x or p.x)), (p.y - (p.init_y or p.y))) > 1e-6]
    return [
        len(planets) / 44.0,
        len(rotating) / 44.0,
        (len(planets) - len(rotating)) / 44.0,
        total_prod / 204.0 if total_prod else 0.0,
        sum(p.production for p in rotating) / total_prod if total_prod else 0.0,
        *(by_q[q] / total_prod if total_prod else 0.0 for q in ["Q1", "Q2", "Q3", "Q4"]),
        *(start_q[q] for q in ["Q1", "Q2", "Q3", "Q4"]),
        min(abs(step0.angular_velocity) / 0.05, 1.0),
        len(step0.comet_planet_ids) / 8.0,
    ]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0

