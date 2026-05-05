from __future__ import annotations

from collections import defaultdict

from clawser.clawser.replay.schema import Replay


def build_series(replay: Replay) -> dict:
    owners = sorted({p.owner for step in replay.steps for p in step.planets if p.owner >= 0})
    data = {
        "step": [],
        "fleet_count": [],
        "remaining_time_min": [],
        "players": {str(owner): {"ships": [], "production": [], "planet_count": [], "fleets": []} for owner in owners},
    }
    for step in replay.steps:
        data["step"].append(step.index)
        data["fleet_count"].append(len(step.fleets))
        times = [p.remaining_overage_time for p in step.players if p.remaining_overage_time is not None]
        data["remaining_time_min"].append(min(times) if times else None)
        planet_stats = defaultdict(lambda: {"ships": 0.0, "production": 0.0, "planet_count": 0})
        fleet_stats = defaultdict(int)
        for planet in step.planets:
            if planet.owner >= 0:
                planet_stats[planet.owner]["ships"] += planet.ships
                planet_stats[planet.owner]["production"] += planet.production
                planet_stats[planet.owner]["planet_count"] += 1
        for fleet in step.fleets:
            if fleet.owner >= 0:
                fleet_stats[fleet.owner] += 1
        for owner in owners:
            slot = data["players"][str(owner)]
            slot["ships"].append(planet_stats[owner]["ships"])
            slot["production"].append(planet_stats[owner]["production"])
            slot["planet_count"].append(planet_stats[owner]["planet_count"])
            slot["fleets"].append(fleet_stats[owner])
    return data

