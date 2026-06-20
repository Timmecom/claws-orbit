"""Turn one replay into supervised (window, target) samples.

For each valid decision step i we stack the per-step feature vectors for steps
[i-WINDOW+1 .. i] into a (WINDOW, n_features) block, and compute the per-seat
net-gain target at i+HORIZON.

Drop rules (frozen):
  - warm-up: only emit i >= WINDOW-1 (full look-back available)
  - horizon: only emit i + HORIZON <= last step index
"""

from __future__ import annotations

import numpy as np

from ..config import WINDOW, HORIZON, MIN_DECISION_STEP
from ..data.replays import Replay
from ..targets import target_vector
from .geometry import assign_seats
from .per_player import step_vector, feature_names


def replay_windows(replay: Replay):
    """Yield arrays for one replay: (X, y, names, target_seats).

    X: (n_windows, WINDOW, n_features) float32
    y: (n_windows, n_targets)          float32
    Returns (None, None, ...) if the replay is too short to produce a sample.
    """
    seats = assign_seats(replay)
    num_players = replay.num_agents
    n_steps = replay.num_steps
    last_decision = n_steps - 1 - HORIZON           # inclusive
    if last_decision < MIN_DECISION_STEP:
        return None, None, feature_names(len(seats)), seats

    # Precompute each step's feature vector once (windows overlap heavily).
    # Step s needs step s+1 for the group-D launch diff; every step we touch
    # (s <= last_decision < n_steps-1) has a successor.
    max_step_needed = last_decision                  # = highest i; window tops out at i
    vecs: list[np.ndarray | None] = [None] * (max_step_needed + 1)
    for s in range(0, max_step_needed + 1):
        nxt = replay.steps[s + 1] if s + 1 < n_steps else None
        vecs[s] = step_vector(replay.steps[s], nxt, seats, num_players)

    X_list, y_list = [], []
    for i in range(MIN_DECISION_STEP, last_decision + 1):
        window = np.stack(vecs[i - WINDOW + 1: i + 1])          # (WINDOW, n_features)
        target = target_vector(replay.steps[i], replay.steps[i + HORIZON], seats)
        X_list.append(window)
        y_list.append(target)

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.float32)
    return X, y, feature_names(len(seats)), seats
