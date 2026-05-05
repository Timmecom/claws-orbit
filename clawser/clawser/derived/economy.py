from __future__ import annotations

from .registry import derived_metric


@derived_metric(name="idle_ship_share", category="economy", description="Share of all owned ships sitting on planets at the final step.")
def idle_ship_share(replay):
    final = replay.step_at(replay.num_steps - 1)
    planet_ships = sum(p.ships for p in final.planets if p.owner >= 0)
    fleet_ships = sum(f.ships for f in final.fleets if f.owner >= 0)
    total = planet_ships + fleet_ships
    return {"planet_ships": planet_ships, "fleet_ships": fleet_ships, "idle_share": planet_ships / total if total else 0.0}


@derived_metric(name="production_control_delta", category="economy", description="Final production controlled by player minus opponent average.")
def production_control_delta(replay):
    final = replay.step_at(replay.num_steps - 1)
    totals: dict[int, float] = {}
    for planet in final.planets:
        if planet.owner >= 0:
            totals[planet.owner] = totals.get(planet.owner, 0.0) + planet.production
    return totals

