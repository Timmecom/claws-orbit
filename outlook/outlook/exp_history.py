"""Diagnostic: does the 10-step history matter, or is the model just reading the
latest snapshot?

Compares the normal window against one where every timestep is the PRESENT step
copied WINDOW times (history erased, shape unchanged). If "present x10" matches
"full", the temporal/transient information is not being used -- we need richer
features, not more time steps. Run on the cached set (no rebuild).
Usage: python -m outlook.outlook.exp_history
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np

from .config import SCALE_SHIPS, SCALE_PLANETS, SCALE_PRODUCTION
from .datasets import build_dataset
from .models import gbdt, seq

_KIND = ("ships", "planets", "prod")
_BASE = (SCALE_SHIPS, SCALE_PLANETS, SCALE_PRODUCTION)


def _per_kind_raw(y_raw, pred_raw):
    mae = np.abs(pred_raw - y_raw).mean(axis=0)
    n = mae.shape[0]
    return {_KIND[k]: float(np.mean(mae[range(k, n, 3)])) for k in range(3)}


def _to_raw(y):
    n = y.shape[1]
    s = np.array([_BASE[t % 3] for t in range(n)], dtype=np.float32)
    return y * s


def _present_only(ds):
    """Replace all timesteps with the present (last) step, keeping shape."""
    w = ds.X_train.shape[1]
    return dataclasses.replace(
        ds,
        X_train=np.repeat(ds.X_train[:, -1:, :], w, axis=1).copy(),
        X_val=np.repeat(ds.X_val[:, -1:, :], w, axis=1).copy(),
    )


def main(mode: str = "4p", limit: int = 300):
    ds = build_dataset(mode, limit=limit)
    print(f"mode={mode} games={ds.n_games} train={ds.X_train.shape}\n", flush=True)
    y_val_raw = _to_raw(ds.y_val)

    rows = [("zero", _per_kind_raw(y_val_raw, np.zeros_like(y_val_raw)))]
    for label, d in (("full", ds), ("present_x10", _present_only(ds))):
        t = time.time()
        _m, gp = gbdt.train_gbdt(d.flat_train(), d.y_train, d.flat_val(), d.y_val,
                                 params=dict(n_estimators=400))
        rows.append((f"gbdt {label}", _per_kind_raw(_to_raw(d.y_val), _to_raw(gp))))
        pr, yr = seq.train_seq("gru", d, ships_scale=200.0)
        rows.append((f"gru  {label}", _per_kind_raw(yr, pr)))
        print(f"  done {label} ({time.time()-t:.0f}s)", flush=True)

    print(f"\n{'config':18s} {'ships':>8s} {'planets':>8s} {'prod':>8s}")
    for name, k in rows:
        print(f"{name:18s} {k['ships']:8.2f} {k['planets']:8.3f} {k['prod']:8.3f}")


if __name__ == "__main__":
    main()
