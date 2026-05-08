from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from clawser.clawser.replay.schema import Planet, Replay


def quadrant(x: float, y: float) -> str:
    if x >= 50 and y >= 50:
        return "Q1"
    if x < 50 and y >= 50:
        return "Q2"
    if x < 50 and y < 50:
        return "Q3"
    return "Q4"


def production_by_quadrant(planets: list[Planet]) -> dict[str, float]:
    totals = {"Q1": 0.0, "Q2": 0.0, "Q3": 0.0, "Q4": 0.0}
    for planet in planets:
        totals[quadrant(planet.x, planet.y)] += planet.production
    return totals


def quadrant_quotient(production_share: float, rotating_share_in_quadrant: float) -> float:
    return production_share * (1 + 0.5 * rotating_share_in_quadrant)


def quadrant_breakdown(planets: Iterable[Planet], rotating_set: set[int]) -> dict[str, dict[str, float]]:
    items = list(planets)
    totals = {q: {"planet_count": 0, "rotating_count": 0, "production": 0.0} for q in ["Q1", "Q2", "Q3", "Q4"]}
    total_production = sum(p.production for p in items)
    for planet in items:
        q = quadrant(planet.x, planet.y)
        totals[q]["planet_count"] += 1
        totals[q]["production"] += planet.production
        if planet.id in rotating_set:
            totals[q]["rotating_count"] += 1
    for q, entry in totals.items():
        production_share = entry["production"] / total_production if total_production else 0.0
        rotating_share = entry["rotating_count"] / entry["planet_count"] if entry["planet_count"] else 0.0
        entry["production_share"] = production_share
        entry["rotating_share"] = rotating_share
        entry["quotient"] = quadrant_quotient(production_share, rotating_share)
    return totals


def ownership_by_quadrant(replay: Replay, step_index: int = 0) -> dict[str, dict[str, float]]:
    step = replay.step_at(step_index)
    owners: dict[str, dict[str, float]] = defaultdict(lambda: {"planets": 0.0, "production": 0.0, "ships": 0.0})
    for planet in step.planets:
        key = f"player_{planet.owner}" if planet.owner >= 0 else "neutral"
        q = quadrant(planet.x, planet.y)
        owners[f"{key}_{q}"]["planets"] += 1
        owners[f"{key}_{q}"]["production"] += planet.production
        owners[f"{key}_{q}"]["ships"] += planet.ships
    return dict(owners)
