"""Group J -- windowed launch-behaviour features (the temporal signal).

Motivation (measured, not assumed). Over 80 episodes:
  - a seat's launch volume is ~94% autocorrelated:
        corr(past_launch_vol[10], future_launch_vol[15]) = 0.968, R^2 = 0.94
  - yet feeding the raw 10-step window never beat present-x10 (history "unused").
The reconciliation: the per-step launch columns (group D) ARE in every window
frame, but neither GBDT (splits on single cells) nor the GRU could AGGREGATE
them into a launch *rate* across timesteps. Group J performs that aggregation
explicitly -- handing the model the near-deterministic behavioural signal that
the future-launch (and thus future-combat) volume depends on.

This experiment derives J from the EXISTING cached window (no rebuild) by
aggregating the group-D launch columns over the time axis, then A/B-tests
+E+F+G+I  vs  +E+F+G+I+J  on GBDT and GRU, same games/split as exp_feats.

Usage: python -m outlook.outlook.exp_launch
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np

from .config import SCALE_SHIPS, SCALE_PLANETS, SCALE_PRODUCTION, WINDOW
from .datasets import build_dataset
from .models import gbdt, seq

_KIND = ("ships", "planets", "prod")
_BASE = (SCALE_SHIPS, SCALE_PLANETS, SCALE_PRODUCTION)


def _per_kind_raw(y_raw, pred_raw):
    mae = np.abs(pred_raw - y_raw).mean(axis=0)
    n = mae.shape[0]
    return {_KIND[k]: float(np.mean(mae[range(k, n, 3)])) for k in range(3)}


def _to_raw(y_base):
    n = y_base.shape[1]
    s = np.array([_BASE[t % 3] for t in range(n)], dtype=np.float32)
    return y_base * s


def _col(names, suffix):
    """Index of the per-seat column whose name ends with ``suffix`` (per slot)."""
    out = {}
    for i, n in enumerate(names):
        if n.endswith(suffix):
            slot = n[1]  # "s{slot}_..."
            out[slot] = i
    return out


def _launch_aggregates(X: np.ndarray, names: list[str]) -> tuple[np.ndarray, list[str]]:
    """Compute group-J windowed launch-behaviour features from group-D columns.

    X: (n, WINDOW, F). Returns (J, j_names) with J shaped (n, n_seats*8).
    """
    n, W, _ = X.shape
    c_ships = _col(names, "_launch_ships")
    c_n = _col(names, "_launch_n")
    c_enemy = _col(names, "_launch_enemy_ships")
    slots = sorted(c_ships.keys())
    feats = []
    jn = []
    eps = 1.0
    for s in slots:
        ls = X[:, :, c_ships[s]]          # (n, W) ships launched per frame
        ln = X[:, :, c_n[s]]              # (n, W) fleets launched per frame
        le = X[:, :, c_enemy[s]]          # (n, W) ships launched at enemies
        sum_ships = ls.sum(axis=1)
        sum_n = ln.sum(axis=1)
        sum_enemy = le.sum(axis=1)
        rate_ships = ls.mean(axis=1)
        rate_n = ln.mean(axis=1)
        freq = (ln > 0).mean(axis=1)                          # activity fraction
        mean_fleet = sum_ships / np.maximum(eps, sum_n)        # avg fleet size
        enemy_frac = sum_enemy / np.maximum(eps, sum_ships)    # aggression
        rate_ships_3 = ls[:, -3:].mean(axis=1)                 # recent rate
        accel = rate_ships_3 - rate_ships                      # rising aggression?
        for arr, lab in [
            (sum_ships, "j_cum_ships"), (rate_ships, "j_rate_ships"),
            (rate_n, "j_rate_n"), (freq, "j_freq"),
            (mean_fleet, "j_mean_fleet"), (enemy_frac, "j_enemy_frac"),
            (rate_ships_3, "j_rate_ships3"), (accel, "j_accel"),
        ]:
            feats.append(arr.astype(np.float32))
            jn.append(f"s{s}_{lab}")
    J = np.stack(feats, axis=1)           # (n, n_seats*8)
    return J, jn


def _augment(ds, Jtr, Jva, jnames):
    """Append J (broadcast across the time axis) so GBDT and GRU both see it."""
    W = ds.X_train.shape[1]
    Xtr = np.concatenate([ds.X_train, np.repeat(Jtr[:, None, :], W, axis=1)], axis=2)
    Xva = np.concatenate([ds.X_val, np.repeat(Jva[:, None, :], W, axis=1)], axis=2)
    return dataclasses.replace(
        ds, X_train=Xtr.astype(np.float32), X_val=Xva.astype(np.float32),
        feature_names=list(ds.feature_names) + jnames,
    )


def main(mode: str = "4p", limit: int = 300):
    ds = build_dataset(mode, limit=limit)
    names = ds.feature_names
    Jtr, jn = _launch_aggregates(ds.X_train, names)
    Jva, _ = _launch_aggregates(ds.X_val, names)
    print(f"mode={mode} games={ds.n_games} base_features={len(names)} "
          f"J cols={len(jn)} train={ds.X_train.shape}\n", flush=True)
    ds_j = _augment(ds, Jtr, Jva, jn)

    configs = {"+E+F+G+I": ds, "+E+F+G+I+J": ds_j}
    rows = [("zero", "-", _per_kind_raw(_to_raw(ds.y_val), np.zeros_like(ds.y_val)))]
    for label, d in configs.items():
        t = time.time()
        _m, gp = gbdt.train_gbdt(d.flat_train(), d.y_train, d.flat_val(), d.y_val,
                                 params=dict(n_estimators=400))
        rows.append((f"gbdt {label}", f"{d.X_train.shape[2]}c",
                     _per_kind_raw(_to_raw(d.y_val), _to_raw(gp))))
        pr, yr = seq.train_seq("gru", d, ships_scale=200.0)
        rows.append((f"gru  {label}", f"{d.X_train.shape[2]}c", _per_kind_raw(yr, pr)))
        print(f"  done {label} ({time.time()-t:.0f}s)", flush=True)

    print(f"\n{'model/config':24s} {'cols':>5s} {'ships':>8s} {'planets':>8s} {'prod':>8s}")
    for name, c, k in rows:
        print(f"{name:24s} {c:>5s} {k['ships']:8.2f} {k['planets']:8.3f} {k['prod']:8.3f}")


if __name__ == "__main__":
    main()
