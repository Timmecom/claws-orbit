from __future__ import annotations

from collections import defaultdict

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

