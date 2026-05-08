from __future__ import annotations

from collections import defaultdict

from .registry import derived_metric


@derived_metric(name="production_share_volatility", category="volatility", description="Standard deviation of each player's production share over sampled steps.", viz_type="per_player_bar")
def production_share_volatility(replay):
    import statistics
    samples = defaultdict(list)
    stride = max(1, replay.num_steps // 80)
    for step in replay.steps[::stride]:
        total = sum(p.production for p in step.planets if p.owner >= 0)
        by_owner = defaultdict(float)
        for planet in step.planets:
            if planet.owner >= 0:
                by_owner[planet.owner] += planet.production
        for owner, value in by_owner.items():
            samples[owner].append(value / total if total else 0.0)
    return {owner: statistics.pstdev(values) if len(values) > 1 else 0.0 for owner, values in samples.items()}


@derived_metric(name="lead_changes", category="volatility", description="Number of ship-lead changes between players.", viz_type="scalar")
def lead_changes(replay):
    leader = None
    changes = 0
    for step in replay.steps:
        ships = defaultdict(float)
        for planet in step.planets:
            if planet.owner >= 0:
                ships[planet.owner] += planet.ships
        if not ships:
            continue
        current = max(ships.items(), key=lambda item: item[1])[0]
        if leader is not None and current != leader:
            changes += 1
        leader = current
    return changes
