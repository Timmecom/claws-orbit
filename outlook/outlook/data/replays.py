"""Self-contained replay loader for the outlook package.

We deliberately do NOT import the existing ``clawser`` package: keeping
``outlook`` dependency-free makes the eventual Rust port cleaner. The raw field
order below was verified byte-for-byte against real Kaggle episodes and against
clawser/clawser/replay/schema.py:

    planet = [id, owner, x, y, radius, ships, production]
    fleet  = [id, owner, x, y, angle, from_planet_id, ships]
    action = [from_planet_id, angle, ships]

Every per-step state is read from agent 0's ``observation`` (the canonical
player-0 frame), so the board is always in one consistent rotation and player 0
sits in the bottom-right quadrant.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

NEUTRAL = -1


@dataclass(slots=True)
class Planet:
    id: int
    owner: int
    x: float
    y: float
    radius: float
    ships: float
    production: float
    is_comet: bool = False

    @classmethod
    def from_raw(cls, raw: list[Any], comet_ids: set[int]) -> "Planet":
        return cls(int(raw[0]), int(raw[1]), float(raw[2]), float(raw[3]),
                   float(raw[4]), float(raw[5]), float(raw[6]),
                   is_comet=int(raw[0]) in comet_ids)


@dataclass(slots=True)
class Fleet:
    id: int
    owner: int
    x: float
    y: float
    angle: float
    from_planet_id: int
    ships: float

    @classmethod
    def from_raw(cls, raw: list[Any]) -> "Fleet":
        return cls(int(raw[0]), int(raw[1]), float(raw[2]), float(raw[3]),
                   float(raw[4]), int(raw[5]), float(raw[6]))


@dataclass(slots=True)
class Step:
    index: int
    planets: list[Planet]
    fleets: list[Fleet]
    angular_velocity: float
    comet_ids: set[int]
    # initial planet positions (player-0 frame), used once to assign seats/quadrants
    initial_planets: list[Planet] = field(default_factory=list)


@dataclass(slots=True)
class Replay:
    episode_id: str
    num_agents: int
    team_names: list[str]
    rewards: list[float | None]
    statuses: list[str]
    seed: int | None
    steps: list[Step]

    @property
    def num_steps(self) -> int:
        return len(self.steps)


def load_replay(path: str | Path) -> Replay:
    """Parse one Kaggle episode JSON into a Replay (player-0 canonical frame)."""
    p = Path(path)
    payload = json.loads(p.read_text(encoding="utf-8"))
    info = payload.get("info") or {}
    raw_steps = payload.get("steps") or []

    num_agents = len(raw_steps[0]) if raw_steps and raw_steps[0] else len(payload.get("statuses") or [])

    steps: list[Step] = []
    for idx, agent_rows in enumerate(raw_steps):
        if not agent_rows:
            continue
        obs = (agent_rows[0] or {}).get("observation") or {}  # player-0 frame
        comet_ids = {int(c) for c in (obs.get("comet_planet_ids") or [])}
        planets = [Planet.from_raw(r, comet_ids) for r in (obs.get("planets") or [])]
        fleets = [Fleet.from_raw(r) for r in (obs.get("fleets") or [])]
        initial = [Planet.from_raw(r, comet_ids) for r in (obs.get("initial_planets") or [])]
        steps.append(Step(
            index=int(obs.get("step", idx)),
            planets=planets,
            fleets=fleets,
            angular_velocity=float(obs.get("angular_velocity", 0.0)),
            comet_ids=comet_ids,
            initial_planets=initial,
        ))

    statuses = list(payload.get("statuses") or [])
    return Replay(
        episode_id=str(info.get("EpisodeId") or payload.get("id") or p.stem),
        num_agents=num_agents,
        team_names=list(info.get("TeamNames") or []),
        rewards=list(payload.get("rewards") or []),
        statuses=statuses,
        seed=info.get("seed"),
        steps=steps,
    )
