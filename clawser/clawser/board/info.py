from __future__ import annotations

import math
import statistics

from .quadrants import production_by_quadrant, quadrant, quadrant_breakdown
from clawser.clawser.replay.schema import Replay


def board_info(replay: Replay) -> dict:
    step0 = replay.step_at(0)
    planets = step0.initial_planets or step0.planets
    rotating = [p for p in planets if (p.init_x is not None and (abs(p.x - p.init_x) > 1e-6 or abs(p.y - p.init_y) > 1e-6))]
    rotating_ids = {p.id for p in rotating}
    total_prod = sum(p.production for p in planets)
    rotating_prod = sum(p.production for p in rotating)
    static_prod = total_prod - rotating_prod
    by_q = production_by_quadrant(planets)
    shares = {q: (value / total_prod if total_prod else 0.0) for q, value in by_q.items()}
    starting = [p for p in step0.planets if p.owner >= 0]
    largest = max(planets, key=lambda p: (p.production, p.ships), default=None)
    closest = None
    for i, left in enumerate(starting):
        for right in starting[i + 1:]:
            if left.owner == right.owner:
                continue
            distance = math.hypot(left.x - right.x, left.y - right.y)
            if closest is None or distance < closest["distance"]:
                closest = {"left_id": left.id, "right_id": right.id, "distance": distance}
    config_keys = ["episodeSteps", "shipSpeed", "cometSpeed", "actTimeout"]
    configuration = {key: replay.configuration.get(key) for key in config_keys if key in replay.configuration}
    return {
        "replay": replay.summary(),
        "episode_id": replay.episode_id,
        "seed": replay.seed,
        "configuration": configuration,
        "team_names": replay.team_names,
        "planet_count": len(planets),
        "rotating_planet_count": len(rotating),
        "static_planet_count": len(planets) - len(rotating),
        "total_production": total_prod,
        "rotating_production": rotating_prod,
        "static_production": static_prod,
        "rotating_production_share": rotating_prod / total_prod if total_prod else 0.0,
        "production_per_planet": total_prod / len(planets) if planets else 0.0,
        "production_stddev": statistics.pstdev([p.production for p in planets]) if len(planets) > 1 else 0.0,
        "total_initial_ships": sum(p.ships for p in planets),
        "angular_velocity": step0.angular_velocity,
        "comet_count": len(step0.comet_planet_ids),
        "comet_planet_ids": step0.comet_planet_ids,
        "production_by_quadrant": by_q,
        "production_share_by_quadrant": shares,
        "quadrants": quadrant_breakdown(planets, rotating_ids),
        "largest_planet": None if largest is None else {
            "id": largest.id,
            "production": largest.production,
            "ships": largest.ships,
            "owner": largest.owner,
            "quadrant": quadrant(largest.x, largest.y),
        },
        "closest_starting_pair": closest,
        "initial_planets": [p.as_dict() for p in planets],
        "starting_planets": [
            {
                "id": p.id,
                "owner": p.owner,
                "team_name": replay.team_names[p.owner] if 0 <= p.owner < len(replay.team_names) else f"Player {p.owner}",
                "quadrant": quadrant(p.x, p.y),
                "ships": p.ships,
                "production": p.production,
                "init_x": p.init_x,
                "init_y": p.init_y,
                "radius": p.radius,
            }
            for p in starting
        ],
    }
