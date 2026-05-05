from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Planet:
    id: int
    owner: int
    x: float
    y: float
    radius: float
    ships: float
    production: float
    init_x: float | None = None
    init_y: float | None = None
    is_comet: bool = False

    @classmethod
    def from_raw(cls, raw: list[Any], initial: "Planet | None" = None, comet_ids: set[int] | None = None) -> "Planet":
        pid = int(raw[0])
        return cls(
            id=pid,
            owner=int(raw[1]),
            x=float(raw[2]),
            y=float(raw[3]),
            radius=float(raw[4]),
            ships=float(raw[5]),
            production=float(raw[6]),
            init_x=float(initial.x) if initial else float(raw[2]),
            init_y=float(initial.y) if initial else float(raw[3]),
            is_comet=pid in (comet_ids or set()),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "owner": self.owner,
            "x": self.x,
            "y": self.y,
            "radius": self.radius,
            "ships": self.ships,
            "production": self.production,
            "init_x": self.init_x,
            "init_y": self.init_y,
            "is_comet": self.is_comet,
        }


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
        return cls(
            id=int(raw[0]),
            owner=int(raw[1]),
            x=float(raw[2]),
            y=float(raw[3]),
            angle=float(raw[4]),
            from_planet_id=int(raw[5]),
            ships=float(raw[6]),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "owner": self.owner,
            "x": self.x,
            "y": self.y,
            "angle": self.angle,
            "from_planet_id": self.from_planet_id,
            "ships": self.ships,
        }


@dataclass(slots=True)
class Action:
    from_planet_id: int
    angle: float
    ships: float

    @classmethod
    def from_raw(cls, raw: list[Any]) -> "Action":
        return cls(int(raw[0]), float(raw[1]), float(raw[2]))

    def as_dict(self) -> dict[str, Any]:
        return {"from_planet_id": self.from_planet_id, "angle": self.angle, "ships": self.ships}


@dataclass(slots=True)
class PlayerStep:
    player: int
    action: list[Action]
    reward: float | None
    status: str
    remaining_overage_time: float | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "player": self.player,
            "action": [a.as_dict() for a in self.action],
            "reward": self.reward,
            "status": self.status,
            "remaining_overage_time": self.remaining_overage_time,
        }


@dataclass(slots=True)
class Step:
    index: int
    planets: list[Planet]
    fleets: list[Fleet]
    players: list[PlayerStep]
    angular_velocity: float = 0.0
    comet_planet_ids: list[int] = field(default_factory=list)
    comets: list[dict[str, Any]] = field(default_factory=list)
    next_fleet_id: int = 0
    initial_planets: list[Planet] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "planets": [p.as_dict() for p in self.planets],
            "fleets": [f.as_dict() for f in self.fleets],
            "players": [p.as_dict() for p in self.players],
            "angular_velocity": self.angular_velocity,
            "comet_planet_ids": self.comet_planet_ids,
            "comets": self.comets,
            "next_fleet_id": self.next_fleet_id,
        }


@dataclass(slots=True)
class Replay:
    id: str
    source_path: str
    episode_id: str
    seed: int | None
    team_names: list[str]
    rewards: list[float | None]
    statuses: list[str]
    configuration: dict[str, Any]
    steps: list[Step]
    raw_info: dict[str, Any] = field(default_factory=dict)

    @property
    def num_steps(self) -> int:
        return len(self.steps)

    @property
    def num_players(self) -> int:
        return len(self.team_names) or (len(self.steps[0].players) if self.steps else 0)

    def step_at(self, index: int) -> Step:
        if not self.steps:
            raise IndexError("Replay has no steps")
        return self.steps[max(0, min(index, len(self.steps) - 1))]

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "episode_id": self.episode_id,
            "seed": self.seed,
            "team_names": self.team_names,
            "rewards": self.rewards,
            "statuses": self.statuses,
            "steps": self.num_steps,
            "source_path": self.source_path,
        }

