"""Ships-scaler experiment: does ÷600 rebalance the joint neural loss?

At ÷200 the ships target (std~1.1) dominates the summed loss vs planets/prod
(std~0.33); at ÷600 the three kinds are comparable (~0.35). If ships was
"dragging the training down", ÷600 should IMPROVE planets/production (and may
slightly cost ships). GBDT is scale-invariant (per-target), shown once as a
reference. All metrics are RAW MAE. Usage: python -m outlook.outlook.exp_scale
"""

from __future__ import annotations

import time

import numpy as np

from .config import SCALE_SHIPS, SCALE_PLANETS, SCALE_PRODUCTION
from .datasets import build_dataset
from .models import seq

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


def main(mode: str = "4p"):
    ds = build_dataset(mode)
    print(f"mode={mode} games={ds.n_games} train={ds.X_train.shape}\n")
    y_val_raw = _to_raw(ds.y_val)

    rows = []

    # scale-invariant reference (GBDT already measured on this split: 72.5/0.76/2.15)
    rows.append(("zero", "-", _per_kind_raw(y_val_raw, np.zeros_like(y_val_raw))))

    # neural nets at two ship scalings (same seed/everything else)
    for ships_scale in (200.0, 600.0):
        for kind in ("mlp", "gru", "lstm"):
            t = time.time()
            pred_raw, y_raw = seq.train_seq(kind, ds, ships_scale=ships_scale, seed=0)
            k = _per_kind_raw(y_raw, pred_raw)
            rows.append((kind, f"/{int(ships_scale)}", k))
            print(f"  {kind:5s} ships/{int(ships_scale):3d}: "
                  f"ships {k['ships']:.2f} planets {k['planets']:.3f} prod {k['prod']:.3f} "
                  f"({time.time()-t:.0f}s)")

    print(f"\n{'model':6s} {'ships_scale':>11s} {'ships':>8s} {'planets':>8s} {'prod':>8s}")
    for name, sc, k in rows:
        print(f"{name:6s} {sc:>11s} {k['ships']:8.2f} {k['planets']:8.3f} {k['prod']:8.3f}")

    # explicit ÷200 vs ÷600 delta per neural model (− = ÷600 better)
    print("\n÷600 minus ÷200 (negative = ÷600 improves that kind):")
    by = {(n, sc): k for n, sc, k in rows}
    for kind in ("mlp", "gru", "lstm"):
        a, b = by[(kind, "/200")], by[(kind, "/600")]
        print(f"  {kind:5s} ships {b['ships']-a['ships']:+7.2f}  "
              f"planets {b['planets']-a['planets']:+.3f}  prod {b['prod']-a['prod']:+.3f}")


if __name__ == "__main__":
    main()
