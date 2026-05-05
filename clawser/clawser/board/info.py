from __future__ import annotations

from .quadrants import production_by_quadrant, quadrant
from clawser.clawser.replay.schema import Replay


def board_info(replay: Replay) -> dict:
    step0 = replay.step_at(0)
    planets = step0.initial_planets or step0.planets
    rotating = [p for p in planets if (p.init_x is not None and (abs(p.x - p.init_x) > 1e-6 or abs(p.y - p.init_y) > 1e-6))]
    total_prod = sum(p.production for p in planets)
    by_q = production_by_quadrant(planets)
    shares = {q: (value / total_prod if total_prod else 0.0) for q, value in by_q.items()}
    starting = [p for p in step0.planets if p.owner >= 0]
    return {
        "replay": replay.summary(),
        "planet_count": len(planets),
        "rotating_planet_count": len(rotating),
        "static_planet_count": len(planets) - len(rotating),
        "total_production": total_prod,
        "total_initial_ships": sum(p.ships for p in planets),
        "angular_velocity": step0.angular_velocity,
        "comet_count": len(step0.comet_planet_ids),
        "production_by_quadrant": by_q,
        "production_share_by_quadrant": shares,
        "starting_planets": [
            {"id": p.id, "owner": p.owner, "quadrant": quadrant(p.x, p.y), "ships": p.ships, "production": p.production}
            for p in starting
        ],
    }

