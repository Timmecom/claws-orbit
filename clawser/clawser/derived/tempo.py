from __future__ import annotations

from .registry import derived_metric


@derived_metric(name="turns_to_first_launch", category="tempo", description="First step where each player submitted a launch action.")
def turns_to_first_launch(replay):
    first: dict[int, int] = {}
    for step in replay.steps:
        for player in step.players:
            if player.action and player.player not in first:
                first[player.player] = step.index
    return first


@derived_metric(name="expansion_rate", category="tempo", description="Owned planet-count gain per 100 steps from start to finish.")
def expansion_rate(replay):
    start = replay.step_at(0)
    final = replay.step_at(replay.num_steps - 1)
    owners = sorted({p.owner for p in final.planets + start.planets if p.owner >= 0})
    duration = max(final.index - start.index, 1)
    result = {}
    for owner in owners:
        s = sum(1 for p in start.planets if p.owner == owner)
        f = sum(1 for p in final.planets if p.owner == owner)
        result[owner] = {"start": s, "final": f, "per_100_steps": (f - s) * 100.0 / duration}
    return result

