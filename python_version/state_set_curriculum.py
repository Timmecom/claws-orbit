from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import pickle
from typing import Any, Iterable

import numpy as np


DEFAULT_PRIORITY_EPS = 1e-6


@dataclass(slots=True)
class StateStartRecord:
    snapshot: dict[str, Any]
    priority: float
    source_step: int = 0
    source_generation: int = 0
    num_players: int = 2
    learner_seat: int = 0
    step_count: int = 0
    tags: tuple[str, ...] = ()
    stats: dict[str, float] = field(default_factory=dict)
    record_id: int = -1


class StateSetBuffer:
    def __init__(
        self,
        capacity: int,
        *,
        alpha: float = 0.6,
        min_step: int = 0,
        max_step: int | None = None,
        priority_eps: float = DEFAULT_PRIORITY_EPS,
        seed: int = 0,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        self.capacity = int(capacity)
        self.alpha = float(alpha)
        self.min_step = int(min_step)
        self.max_step = None if max_step is None else int(max_step)
        self.priority_eps = float(priority_eps)
        self.rng = np.random.default_rng(seed)
        self._records: list[StateStartRecord] = []
        self._next_id = 0
        self._evict_pos = 0
        self.reject_counts: dict[str, int] = {}
        self._records_by_id: dict[int, StateStartRecord] = {}
        self._diagnostics_cache: dict[str, float | int | dict[str, int]] | None = None

    def _ensure_runtime_indexes(self) -> None:
        if not hasattr(self, "_records_by_id"):
            self._records_by_id = {record.record_id: record for record in self._records}
        if not hasattr(self, "_diagnostics_cache"):
            self._diagnostics_cache = None

    def _invalidate_diagnostics(self) -> None:
        self._diagnostics_cache = None

    def __len__(self) -> int:
        return len(self._records)

    @property
    def records(self) -> tuple[StateStartRecord, ...]:
        return tuple(self._records)

    def _reject(self, reason: str) -> None:
        self.reject_counts[reason] = self.reject_counts.get(reason, 0) + 1

    def _normalize_record(self, record: StateStartRecord | dict[str, Any], priority: float | None) -> StateStartRecord:
        if isinstance(record, StateStartRecord):
            out = record
            if priority is not None:
                out.priority = float(priority)
            return out

        snapshot = record
        num_players = int(snapshot.get("num_agents", snapshot.get("num_players", 0)))
        step_count = int(snapshot.get("step_count", 0))
        learner_seat = int(snapshot.get("learner_seat", 0))
        return StateStartRecord(
            snapshot=snapshot,
            priority=float(priority if priority is not None else snapshot.get("priority", 1.0)),
            num_players=num_players,
            learner_seat=learner_seat,
            step_count=step_count,
        )

    def _is_accepted(self, record: StateStartRecord) -> bool:
        if not isinstance(record.snapshot, dict):
            self._reject("snapshot_not_dict")
            return False
        if bool(record.snapshot.get("done", False)):
            self._reject("terminal")
            return False
        if record.num_players not in (2, 4):
            self._reject("num_players")
            return False
        if record.step_count < self.min_step:
            self._reject("too_early")
            return False
        if self.max_step is not None and record.step_count > self.max_step:
            self._reject("too_late")
            return False
        if record.snapshot.get("schema_version") is None:
            self._reject("missing_schema")
            return False
        return True

    def insert(
        self,
        records: Iterable[StateStartRecord | dict[str, Any]],
        priorities: Iterable[float] | None = None,
    ) -> int:
        self._ensure_runtime_indexes()
        priority_iter = iter(priorities) if priorities is not None else None
        inserted = 0
        for raw in records:
            priority = next(priority_iter) if priority_iter is not None else None
            record = self._normalize_record(raw, priority)
            record.priority = max(float(record.priority), self.priority_eps)
            if not self._is_accepted(record):
                continue
            record.record_id = self._next_id
            self._next_id += 1
            if len(self._records) < self.capacity:
                self._records.append(record)
            else:
                evicted = self._records[self._evict_pos]
                self._records_by_id.pop(evicted.record_id, None)
                self._records[self._evict_pos] = record
                self._evict_pos = (self._evict_pos + 1) % self.capacity
            self._records_by_id[record.record_id] = record
            inserted += 1
        if inserted:
            self._invalidate_diagnostics()
        return inserted

    def sample(
        self,
        count: int,
        *,
        num_players: int | None = None,
        required_tags: Iterable[str] | None = None,
    ) -> list[StateStartRecord]:
        self._ensure_runtime_indexes()
        if count <= 0:
            return []
        required = tuple(required_tags or ())
        if num_players is None or all(record.num_players == int(num_players) for record in self._records):
            candidates = self._records
        else:
            candidates = [
                record for record in self._records
                if record.num_players == int(num_players)
            ]
        if required:
            candidates = [
                record for record in candidates
                if all(tag in record.tags for tag in required)
            ]
        if not candidates:
            return []

        priorities = np.asarray([max(record.priority, self.priority_eps) for record in candidates], dtype=np.float64)
        if self.alpha == 0.0 or not np.isfinite(priorities).all() or float(priorities.sum()) <= 0.0:
            probs = np.full(len(candidates), 1.0 / len(candidates), dtype=np.float64)
        else:
            weights = np.power(priorities, self.alpha)
            probs = weights / weights.sum()
        idx = self.rng.choice(len(candidates), size=min(count, len(candidates)), replace=False, p=probs)
        return [candidates[int(i)] for i in np.atleast_1d(idx)]

    def update_priorities(self, record_ids: Iterable[int], priorities: Iterable[float]) -> int:
        self._ensure_runtime_indexes()
        updated = 0
        for record_id, priority in zip(record_ids, priorities):
            record = self._records_by_id.get(int(record_id))
            if record is None:
                continue
            record.priority = max(float(priority), self.priority_eps)
            updated += 1
        if updated:
            self._invalidate_diagnostics()
        return updated

    def diagnostics(self) -> dict[str, float | int | dict[str, int]]:
        self._ensure_runtime_indexes()
        if self._diagnostics_cache is not None:
            return dict(self._diagnostics_cache)
        priorities = np.asarray([record.priority for record in self._records], dtype=np.float64)
        by_players = {
            "2p": sum(1 for record in self._records if record.num_players == 2),
            "4p": sum(1 for record in self._records if record.num_players == 4),
        }
        tag_counts: dict[str, int] = {}
        for record in self._records:
            for tag in record.tags:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
        if priorities.size == 0:
            result = {
                "fill": 0,
                "capacity": self.capacity,
                "fill_frac": 0.0,
                "priority_mean": 0.0,
                "priority_max": 0.0,
                "priority_min": 0.0,
                "2p_fill": by_players["2p"],
                "4p_fill": by_players["4p"],
                "tag_counts": tag_counts,
                "reject_counts": dict(self.reject_counts),
            }
        else:
            result = {
                "fill": len(self._records),
                "capacity": self.capacity,
                "fill_frac": len(self._records) / self.capacity,
                "priority_mean": float(priorities.mean()),
                "priority_max": float(priorities.max()),
                "priority_min": float(priorities.min()),
                "2p_fill": by_players["2p"],
                "4p_fill": by_players["4p"],
                "tag_counts": tag_counts,
                "reject_counts": dict(self.reject_counts),
            }
        self._diagnostics_cache = result
        return dict(result)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path: str | Path) -> "StateSetBuffer":
        with Path(path).open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, StateSetBuffer):
            raise TypeError(f"{path} did not contain a StateSetBuffer")
        return obj


def priority_from_advantages(advantages: np.ndarray, signal: str = "abs_gae_mean") -> np.ndarray:
    arr = np.asarray(advantages, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("advantages must have shape (n_steps, n_envs)")
    if signal == "abs_gae_mean":
        return np.mean(np.abs(arr), axis=0)
    if signal == "abs_gae_max":
        return np.max(np.abs(arr), axis=0)
    raise ValueError(f"unknown priority signal: {signal}")
