from __future__ import annotations

from dataclasses import dataclass, field

from .schema import Replay


@dataclass
class ReplayStore:
    replays: dict[str, Replay] = field(default_factory=dict)

    def add(self, replay: Replay) -> Replay:
        self.replays[replay.id] = replay
        return replay

    def add_many(self, replays: list[Replay]) -> list[Replay]:
        return [self.add(r) for r in replays]

    def get(self, replay_id: str) -> Replay:
        try:
            return self.replays[replay_id]
        except KeyError as exc:
            raise KeyError(f"Replay {replay_id!r} is not loaded") from exc

    def list(self) -> list[dict]:
        return [r.summary() for r in self.replays.values()]

    def clear(self) -> None:
        self.replays.clear()


STORE = ReplayStore()
