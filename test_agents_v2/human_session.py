from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any


@dataclass
class HumanGameSession:
    my_seat: int = 0
    role_map: list[str] = field(default_factory=lambda: ["A", "B"])
    competitor_labels: list[str] = field(default_factory=lambda: ["You", "Opponent"])
    current_frame: dict[str, Any] | None = None
    current_obs: dict[str, Any] | None = None
    angular_velocity: float = 0.0
    pending_moves: list[list[Any]] = field(default_factory=list)
    action_event: threading.Event = field(default_factory=threading.Event)
    status: str = "init"
    final_result: dict[str, Any] | None = None
    replay_path: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def configure(self, *, role_map: list[str], competitor_labels: list[str]) -> None:
        with self.lock:
            self.role_map = list(role_map)
            self.competitor_labels = list(competitor_labels)

    def publish_turn(self, obs: dict[str, Any], frame: dict[str, Any]) -> None:
        with self.lock:
            self.current_obs = obs
            self.current_frame = frame
            self.angular_velocity = float(obs.get("angular_velocity", 0.0) or 0.0)
            self.pending_moves = []
            self.status = "awaiting"
            self.action_event.clear()

    def submit_action(self, moves: list[list[Any]]) -> None:
        with self.lock:
            if self.status != "awaiting":
                raise ValueError("The game is not waiting for a human action right now.")
            self.pending_moves = [list(move) for move in moves]
            self.status = "stepping"
            self.action_event.set()

    def wait_for_action(self, timeout: float | None) -> list[list[Any]]:
        if not self.action_event.wait(timeout):
            with self.lock:
                if self.action_event.is_set():
                    return [list(move) for move in self.pending_moves]
                self.status = "stepping"
                return []
        with self.lock:
            return [list(move) for move in self.pending_moves]

    def mark_done(self, result: dict[str, Any]) -> None:
        with self.lock:
            self.final_result = result
            self.replay_path = result.get("replay_path")
            if result.get("final_frame") is not None:
                self.current_frame = result["final_frame"]
            self.pending_moves = []
            self.status = "done"
            self.action_event.set()

    def to_state_json(self) -> dict[str, Any]:
        with self.lock:
            frame = self.current_frame
            obs = self.current_obs or {}
            roles = list(self.role_map)
            labels = list(self.competitor_labels)
            my_role = roles[self.my_seat] if self.my_seat < len(roles) else str(self.my_seat)
            my_label = labels[self.my_seat] if self.my_seat < len(labels) else "You"
            planets = frame.get("planets", []) if frame else []
            your_planets = [int(p["id"]) for p in planets if int(p.get("owner", -1)) == self.my_seat]
            result = self.final_result or {}
            winner_roles = result.get("winner_roles")
            return {
                "status": self.status,
                "step": int((frame or {}).get("step", obs.get("step", 0)) or 0),
                "your_seat": self.my_seat,
                "your_role": my_role,
                "your_label": my_label,
                "angular_velocity": self.angular_velocity,
                "frame": frame,
                "your_planets": your_planets,
                "remaining_overage": float(obs.get("remainingOverageTime", 60.0) or 60.0),
                "winner_roles": winner_roles,
                "winner_labels": result.get("winner_labels"),
                "replay_path": self.replay_path,
            }
