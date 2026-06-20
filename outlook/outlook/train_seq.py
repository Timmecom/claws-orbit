"""Compare GBDT vs neural sequence models (MLP, GRU) on the same by-game split.

All models reported in RAW MAE per kind (ships/planets/production) so the
comparison is scaler-independent. Usage: python -m outlook.outlook.train_seq
"""

from __future__ import annotations

import time

import numpy as np

from .config import SCALE_SHIPS, SCALE_PLANETS, SCALE_PRODUCTION
from .datasets import build_dataset
from .models import gbdt, seq

_KIND_NAME = ("ships", "planets", "prod")
_BASE_SCALE = (SCALE_SHIPS, SCALE_PLANETS, SCALE_PRODUCTION)


def _per_kind_raw(y_raw: np.ndarray, pred_raw: np.ndarray) -> dict[str, float]:
    mae = np.abs(pred_raw - y_raw).mean(axis=0)
    n = mae.shape[0]
    return {_KIND_NAME[k]: float(np.mean(mae[range(k, n, 3)])) for k in range(3)}


def _to_raw(y_base: np.ndarray) -> np.ndarray:
    n = y_base.shape[1]
    scales = np.array([_BASE_SCALE[t % 3] for t in range(n)], dtype=np.float32)
    return y_base * scales


def main(mode: str = "4p"):
    ds = build_dataset(mode)
    print(f"mode={mode} games={ds.n_games} features={len(ds.feature_names)} "
          f"train={ds.X_train.shape} val={ds.X_val.shape}\n", flush=True)
    results = {}
    y_val_raw = _to_raw(ds.y_val)

    def _log(name, k, secs):
        print(f"  {name:6s} ships {k['ships']:7.2f}  planets {k['planets']:.3f}  "
              f"prod {k['prod']:.3f}  ({secs:.0f}s)", flush=True)

    # baseline: predict no change (zero)
    results["zero"] = (_per_kind_raw(y_val_raw, np.zeros_like(y_val_raw)), 0.0)
    _log("zero", *results["zero"])

    # GBDT reference (base-scaled -> raw)
    t = time.time()
    _m, gpred = gbdt.train_gbdt(ds.flat_train(), ds.y_train, ds.flat_val(), ds.y_val,
                                params=dict(n_estimators=400))
    results["gbdt"] = (_per_kind_raw(y_val_raw, _to_raw(gpred)), time.time() - t)
    _log("gbdt", *results["gbdt"])

    # neural nets at ships ÷200 (beat ÷600 in the scaler experiment)
    for kind in ("mlp", "gru", "lstm"):
        t = time.time()
        pred_raw, y_raw = seq.train_seq(kind, ds, ships_scale=200.0)
        results[kind] = (_per_kind_raw(y_raw, pred_raw), time.time() - t)
        _log(kind, *results[kind])

    print(f"\n{'model':8s} {'ships':>8s} {'planets':>8s} {'prod':>8s} {'secs':>7s}")
    for name, (k, secs) in results.items():
        print(f"{name:8s} {k['ships']:8.2f} {k['planets']:8.3f} {k['prod']:8.3f} {secs:7.1f}")


if __name__ == "__main__":
    main()
