"""Naive baselines. Any real model must beat these or the features are wrong.

  zero   : predict no change (0 for every target)
  mean   : predict the per-target training mean
  trend  : extrapolate the in-window change to the horizon (persistence) --
           the most informative naive model for a growth/decay process.
"""

from __future__ import annotations

import numpy as np

from ..config import WINDOW, HORIZON, SCALE_SHIPS, SCALE_PLANETS, SCALE_PRODUCTION

# raw value column (in the per-seat feature block) feeding each target kind
_TARGET_SOURCE = {0: "total_ships", 1: "planet_count", 2: "production"}
_TARGET_SCALE = (SCALE_SHIPS, SCALE_PLANETS, SCALE_PRODUCTION)


def zero_baseline(y_shape) -> np.ndarray:
    return np.zeros(y_shape, dtype=np.float32)


def mean_baseline(y_train: np.ndarray, n_rows: int) -> np.ndarray:
    return np.repeat(y_train.mean(axis=0, keepdims=True), n_rows, axis=0)


def trend_baseline(X3d: np.ndarray, feature_names: list[str], n_targets: int) -> np.ndarray:
    """Extrapolate the change observed across the window to the full horizon.

    For target (slot, kind): raw_change = value@last - value@first over the
    WINDOW; predicted H-step scaled gain = raw_change * H/(WINDOW-1) / scale.
    """
    name_to_col = {n: i for i, n in enumerate(feature_names)}
    n = X3d.shape[0]
    pred = np.zeros((n, n_targets), dtype=np.float32)
    factor = HORIZON / (WINDOW - 1)
    n_seats = n_targets // 3
    for slot in range(n_seats):
        for kind in range(3):
            col = name_to_col[f"s{slot}_{_TARGET_SOURCE[kind]}"]
            raw_change = X3d[:, -1, col] - X3d[:, 0, col]
            pred[:, slot * 3 + kind] = raw_change * factor / _TARGET_SCALE[kind]
    return pred
