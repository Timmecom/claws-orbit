from __future__ import annotations

from clawser.clawser.replay.schema import Replay


def key_events(replay: Replay) -> list[dict]:
    events: list[dict] = []
    previous_owner: dict[int, int] = {}
    previous_alive: set[int] | None = None
    for step in replay.steps:
        current_alive = {p.owner for p in step.planets if p.owner >= 0}
        if previous_alive is not None:
            for owner in sorted(previous_alive - current_alive):
                events.append({"step": step.index, "type": "wipeout", "message": f"Player {owner} lost all planets."})
        previous_alive = current_alive
        for planet in step.planets:
            old = previous_owner.get(planet.id)
            if old is not None and old != planet.owner:
                events.append(
                    {
                        "step": step.index,
                        "type": "planet_swap",
                        "planet_id": planet.id,
                        "from": old,
                        "to": planet.owner,
                        "message": f"Planet {planet.id} changed owner from {old} to {planet.owner}.",
                    }
                )
            previous_owner[planet.id] = planet.owner
        for player_step in step.players:
            for action in player_step.action:
                if action.ships >= 25:
                    events.append(
                        {
                            "step": step.index,
                            "type": "big_launch",
                            "player": player_step.player,
                            "from_planet_id": action.from_planet_id,
                            "ships": action.ships,
                            "angle": action.angle,
                            "message": f"Player {player_step.player} launched {action.ships:g} ships from planet {action.from_planet_id}.",
                        }
                    )
    return events[:500]
