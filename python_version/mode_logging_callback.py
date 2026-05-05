"""ModeLoggingCallback — per-mode rollout stats split by 2p/4p episodes.

Reads `info["episode"]` populated by VecMonitor on every done. The episode
dict must include the extra keys we registered in `info_keywords`, including
`mode` ("2p" or "4p"), `is_success`, and the rollout-metric fields
(`invalid_action_rate`, `no_op_rate`, `launches_per_step`,
`planet_captures`, `planet_losses`).

Logs to TensorBoard at every rollout end:
  rollout/{2p,4p}/{ep_rew_mean, ep_len_mean, win_rate, invalid_action_rate,
                   no_op_rate, launches_per_step, planet_captures,
                   planet_losses}
  rollout/mixed_score = p_2p * win_rate_2p + (1 - p_2p) * win_rate_4p
"""
from __future__ import annotations

from collections import deque
from typing import Deque, Dict

from sb4.common.callbacks import BaseCallback


_METRIC_KEYS = (
    "invalid_action_rate",
    "no_op_rate",
    "launches_per_step",
    "planet_captures",
    "planet_losses",
)


class ModeLoggingCallback(BaseCallback):
    def __init__(self, p_2p: float, *, window: int = 100, verbose: int = 0):
        super().__init__(verbose)
        self.p_2p = float(p_2p)
        self._buf_2p: Deque[Dict] = deque(maxlen=window)
        self._buf_4p: Deque[Dict] = deque(maxlen=window)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos") or []
        dones = self.locals.get("dones")
        if dones is None:
            return True
        for i, done in enumerate(dones):
            if not done:
                continue
            info = infos[i] if i < len(infos) else {}
            ep = info.get("episode")
            if not ep:
                continue
            mode = ep.get("mode")
            if mode == "2p":
                self._buf_2p.append(ep)
            elif mode == "4p":
                self._buf_4p.append(ep)
        return True

    def _record_bucket(self, name: str, buf: Deque[Dict]) -> float | None:
        if not buf:
            return None
        n = len(buf)
        rew = sum(float(e.get("r", 0.0)) for e in buf) / n
        length = sum(float(e.get("l", 0.0)) for e in buf) / n
        win = sum(1.0 if e.get("is_success") else 0.0 for e in buf) / n
        self.logger.record(f"rollout/{name}/ep_rew_mean", rew)
        self.logger.record(f"rollout/{name}/ep_len_mean", length)
        self.logger.record(f"rollout/{name}/win_rate", win)
        for key in _METRIC_KEYS:
            vals = [e.get(key) for e in buf if e.get(key) is not None]
            if vals:
                self.logger.record(f"rollout/{name}/{key}", sum(vals) / len(vals))
        return win

    def _on_rollout_end(self) -> None:
        win_2p = self._record_bucket("2p", self._buf_2p)
        win_4p = self._record_bucket("4p", self._buf_4p)
        if win_2p is not None and win_4p is not None:
            mixed = self.p_2p * win_2p + (1.0 - self.p_2p) * win_4p
            self.logger.record("rollout/mixed_score", mixed)
        elif win_2p is not None:
            self.logger.record("rollout/mixed_score", win_2p)
        elif win_4p is not None:
            self.logger.record("rollout/mixed_score", win_4p)
