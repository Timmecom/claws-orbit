from __future__ import annotations

from types import SimpleNamespace
from typing import Any

try:
    from . import arena_core
    from .human_session import HumanGameSession
except ImportError:
    import arena_core
    from human_session import HumanGameSession


def build_frame_from_obs(obs: dict[str, Any], session: HumanGameSession) -> dict[str, Any]:
    observation = SimpleNamespace(**obs)
    item = SimpleNamespace(observation=observation, reward=0.0, status="ACTIVE")
    players = max(2, len(session.role_map), len(session.competitor_labels))
    return arena_core.snapshot_state([item], session.role_map, session.competitor_labels, players)


def make_human_callable(session: HumanGameSession, *, timeout_s: float = 600.0):
    def agent(obs: dict[str, Any]) -> list[list[Any]]:
        frame = build_frame_from_obs(obs, session)
        session.publish_turn(obs=obs, frame=frame)
        return session.wait_for_action(timeout=timeout_s)

    return agent
