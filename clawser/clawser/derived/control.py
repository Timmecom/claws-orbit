from __future__ import annotations

from collections import defaultdict

from .registry import derived_metric
from clawser.clawser.board.quadrants import quadrant


@derived_metric(name="quadrant_control_share", category="control", description="Final production share controlled by player in each quadrant.", viz_type="table", unit="%")
def quadrant_control_share(replay):
    final = replay.step_at(replay.num_steps - 1)
    totals = defaultdict(float)
    owned = defaultdict(lambda: defaultdict(float))
    for planet in final.planets:
        q = quadrant(planet.x, planet.y)
        totals[q] += planet.production
        if planet.owner >= 0:
            owned[planet.owner][q] += planet.production
    return {owner: {q: (owned[owner][q] / totals[q] if totals[q] else 0.0) for q in ["Q1", "Q2", "Q3", "Q4"]} for owner in owned}


@derived_metric(name="quadrant_control_timeline", category="control", description="Production control by quadrant sampled through time.", viz_type="stacked_area")
def quadrant_control_timeline(replay):
    stride = max(1, replay.num_steps // 40)
    samples = []
    for step in replay.steps[::stride]:
        row = {"step": step.index}
        for planet in step.planets:
            if planet.owner >= 0:
                key = f"player_{planet.owner}_{quadrant(planet.x, planet.y)}"
                row[key] = row.get(key, 0.0) + planet.production
        samples.append(row)
    return samples
