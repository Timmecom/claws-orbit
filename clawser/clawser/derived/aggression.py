from __future__ import annotations

from collections import defaultdict

from .registry import derived_metric


@derived_metric(name="launches_per_turn", category="aggression", description="Launch actions per replay step for each player.", viz_type="per_player_bar", unit="/turn", higher_is_better=True)
def launches_per_turn(replay):
    counts = defaultdict(int)
    for step in replay.steps:
        for player in step.players:
            counts[player.player] += len(player.action)
    turns = max(replay.num_steps, 1)
    return {owner: count / turns for owner, count in counts.items()}


@derived_metric(name="avg_ships_per_launch", category="aggression", description="Average committed ships per launch action.", viz_type="per_player_bar", unit="ships", higher_is_better=True)
def avg_ships_per_launch(replay):
    totals = defaultdict(float)
    counts = defaultdict(int)
    for step in replay.steps:
        for player in step.players:
            for action in player.action:
                totals[player.player] += action.ships
                counts[player.player] += 1
    return {owner: totals[owner] / counts[owner] if counts[owner] else 0.0 for owner in set(totals) | set(counts)}


@derived_metric(name="aggression_index", category="aggression", description="Launch frequency multiplied by average ships per launch.", viz_type="per_player_bar", higher_is_better=True)
def aggression_index(replay):
    launch_rate = launches_per_turn(replay)
    avg_ships = avg_ships_per_launch(replay)
    return {owner: launch_rate.get(owner, 0.0) * avg_ships.get(owner, 0.0) for owner in set(launch_rate) | set(avg_ships)}
