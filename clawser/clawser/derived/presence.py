from __future__ import annotations

from collections import defaultdict

from .registry import derived_metric
from clawser.clawser.board.quadrants import quadrant


@derived_metric(name="quadrant_presence", category="presence", description="Per-player planet, production, and ship presence by quadrant.")
def quadrant_presence(replay):
    final = replay.step_at(replay.num_steps - 1)
    data = defaultdict(lambda: defaultdict(lambda: {"planets": 0, "production": 0.0, "ships": 0.0}))
    for planet in final.planets:
        owner = "neutral" if planet.owner < 0 else f"player_{planet.owner}"
        q = quadrant(planet.x, planet.y)
        data[owner][q]["planets"] += 1
        data[owner][q]["production"] += planet.production
        data[owner][q]["ships"] += planet.ships
    return {owner: dict(quads) for owner, quads in data.items()}

