from __future__ import annotations

from typing import Any

import numpy as np

from clawser.clawser.replay.schema import Replay


def _state_tuples(replay: Replay, step_index: int) -> tuple[list[tuple], list[tuple], list[tuple], float, int, int, int]:
    step = replay.step_at(step_index)
    initial_by_id = {p.id: p for p in (step.initial_planets or replay.step_at(0).initial_planets or replay.step_at(0).planets)}
    planets = []
    for p in step.planets:
        init = initial_by_id.get(p.id, p)
        planets.append((p.id, p.owner, p.x, p.y, p.radius, p.ships, p.production, init.x, init.y, p.is_comet))
    fleets = [(f.id, f.owner, f.x, f.y, f.angle, f.from_planet_id, f.ships) for f in step.fleets]
    comets = []
    for comet in step.comets:
        comets.append((list(comet.get("planet_ids") or []), list(comet.get("paths") or []), int(comet.get("path_index", 0))))
    next_planet_id = max([p.id for p in step.planets] or [0]) + 1
    return planets, fleets, comets, step.angular_velocity, step.index, step.next_fleet_id, next_planet_id


def rebuild_obs(replay: Replay, step_index: int, player: int = 0) -> dict[str, Any]:
    try:
        import orbit_wars_rs
    except Exception as exc:
        return {"available": False, "reason": f"orbit_wars_rs unavailable: {exc}", "obs": None}
    try:
        env = orbit_wars_rs.VectorizedOrbitWars(1)
        planets, fleets, comets, angular_velocity, step_count, next_fleet_id, next_planet_id = _state_tuples(replay, step_index)
        env.debug_set_state(0, planets, fleets, comets, angular_velocity, step_count, next_fleet_id, next_planet_id)
        getter_names = ["debug_observation", "get_observation", "observe", "obs"]
        obs = None
        for name in getter_names:
            if hasattr(env, name):
                value = getattr(env, name)(0, player) if callable(getattr(env, name)) else getattr(env, name)
                obs = np.asarray(value, dtype=np.float32).reshape(-1).tolist()
                break
        if obs is None:
            return {"available": False, "reason": "debug_set_state succeeded, but no observation getter was exposed.", "obs": None}
        return {"available": True, "reason": "rebuilt via orbit_wars_rs debug_set_state", "obs": obs}
    except Exception as exc:
        return {"available": False, "reason": f"obs rebuild failed: {exc}", "obs": None}

