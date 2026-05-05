from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .schema import Action, Fleet, Planet, PlayerStep, Replay, Step


def replay_id_for(path: Path, payload: dict[str, Any]) -> str:
    info = payload.get("info") or {}
    episode = info.get("EpisodeId") or payload.get("id")
    if episode:
        return str(episode)
    digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:12]
    return f"{path.stem}-{digest}"


def parse_replay(payload: dict[str, Any], source_path: Path) -> Replay:
    info = payload.get("info") or {}
    rid = replay_id_for(source_path, payload)
    raw_steps = payload.get("steps") or []
    parsed_steps: list[Step] = []
    for idx, agent_rows in enumerate(raw_steps):
        if not agent_rows:
            continue
        first_obs = (agent_rows[0] or {}).get("observation") or {}
        comet_ids = {int(x) for x in first_obs.get("comet_planet_ids") or []}
        initial_by_id = {
            int(raw[0]): Planet.from_raw(raw, comet_ids=comet_ids)
            for raw in (first_obs.get("initial_planets") or [])
        }
        planets = [
            Planet.from_raw(raw, initial=initial_by_id.get(int(raw[0])), comet_ids=comet_ids)
            for raw in (first_obs.get("planets") or [])
        ]
        fleets = [Fleet.from_raw(raw) for raw in (first_obs.get("fleets") or [])]
        players: list[PlayerStep] = []
        for row_index, row in enumerate(agent_rows):
            obs = (row or {}).get("observation") or {}
            actions = [Action.from_raw(a) for a in (row.get("action") or [])]
            players.append(
                PlayerStep(
                    player=int(obs.get("player", row_index)),
                    action=actions,
                    reward=row.get("reward"),
                    status=str(row.get("status", "")),
                    remaining_overage_time=obs.get("remainingOverageTime"),
                )
            )
        parsed_steps.append(
            Step(
                index=int(first_obs.get("step", idx)),
                planets=planets,
                fleets=fleets,
                players=players,
                angular_velocity=float(first_obs.get("angular_velocity", 0.0)),
                comet_planet_ids=sorted(comet_ids),
                comets=list(first_obs.get("comets") or []),
                next_fleet_id=int(first_obs.get("next_fleet_id", 0)),
                initial_planets=list(initial_by_id.values()),
            )
        )
    return Replay(
        id=rid,
        source_path=str(source_path),
        episode_id=str(info.get("EpisodeId") or payload.get("id") or rid),
        seed=info.get("seed"),
        team_names=list(info.get("TeamNames") or []),
        rewards=list(payload.get("rewards") or []),
        statuses=list(payload.get("statuses") or []),
        configuration=dict(payload.get("configuration") or {}),
        steps=parsed_steps,
        raw_info=dict(info),
    )

