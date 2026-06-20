"""LightGBM gradient-boosted trees -- the A/B-testing workhorse.

One regressor per target (fast, gives per-target feature importance). Trains on
the flattened window (n, WINDOW*F). Early-stops on the validation split.
"""

from __future__ import annotations

import numpy as np
import lightgbm as lgb

DEFAULT_PARAMS = dict(
    objective="huber",
    n_estimators=600,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_jobs=-1,
    verbose=-1,
)


def train_gbdt(X_train, y_train, X_val, y_val, params=None):
    """Fit one LightGBM model per target column. Returns (models, predictions)."""
    params = {**DEFAULT_PARAMS, **(params or {})}
    n_targets = y_train.shape[1]
    # contiguous arrays avoid LightGBM's sliced-data peak-memory warning
    X_train = np.ascontiguousarray(X_train)
    X_val = np.ascontiguousarray(X_val)
    models = []
    pred = np.zeros_like(y_val)
    for t in range(n_targets):
        m = lgb.LGBMRegressor(**params)
        m.fit(
            X_train, np.ascontiguousarray(y_train[:, t]),
            eval_set=[(X_val, np.ascontiguousarray(y_val[:, t]))],
            eval_metric="l2",
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        models.append(m)
        pred[:, t] = m.predict(X_val)
    return models, pred
