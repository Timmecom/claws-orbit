from __future__ import annotations

import math
from collections import defaultdict

from .registry import derived_metric


@derived_metric(name="sun_crossings_count", category="combat", description="Approximate count of launches whose ray crosses near the sun.", viz_type="per_player_bar")
def sun_crossings_count(replay):
    counts = defaultdict(int)
    for step in replay.steps:
        for player in step.players:
            for action in player.action:
                src = next((p for p in step.planets if p.id == action.from_planet_id), None)
                if not src:
                    continue
                dx, dy = math.cos(action.angle), math.sin(action.angle)
                px, py = 50 - src.x, 50 - src.y
                projection = px * dx + py * dy
                closest_x, closest_y = src.x + dx * projection, src.y + dy * projection
                if projection > 0 and math.hypot(closest_x - 50, closest_y - 50) < 6:
                    counts[player.player] += 1
    return dict(counts)


@derived_metric(name="interceptions_count", category="combat", description="Steps where a player's fleet count drops, a lightweight battle/interception proxy.", viz_type="per_player_bar")
def interceptions_count(replay):
    previous = defaultdict(int)
    drops = defaultdict(int)
    for step in replay.steps:
        current = defaultdict(int)
        for fleet in step.fleets:
            if fleet.owner >= 0:
                current[fleet.owner] += 1
        for owner, old in previous.items():
            if current[owner] < old:
                drops[owner] += old - current[owner]
        previous = current
    return dict(drops)
