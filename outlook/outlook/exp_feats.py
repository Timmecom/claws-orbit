"""Feature experiment: does group E (incoming threat) improve GBDT + GRU?

Builds the 300-game 4p set once (with group E), then compares full features vs
features-with-E-removed on the SAME games/split (column drop), for GBDT and GRU.
Metrics are RAW MAE per kind. Usage: python -m outlook.outlook.exp_feats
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


def _to_raw(y_base):
    n = y_base.shape[1]
    s = np.array([_BASE[t % 3] for t in range(n)], dtype=np.float32)
    return y_base * s


def _subset(ds, keep: np.ndarray):
    fn = [n for n, k in zip(ds.feature_names, keep) if k]
    return dataclasses.replace(
        ds,
        X_train=ds.X_train[:, :, keep].copy(),
        X_val=ds.X_val[:, :, keep].copy(),
        feature_names=fn,
    )


_F_SUFFIX = ("ships_share", "prod_share", "planet_share",
             "ships_lead", "prod_lead", "net_incoming_ships")


def main(mode: str = "4p", limit: int = 300):
    ds = build_dataset(mode, limit=limit)
    names = ds.feature_names
    is_E = np.array(["incomingE_" in n for n in names])
    is_F = np.array([any(n.endswith(s) for s in _F_SUFFIX) for n in names])
    print(f"mode={mode} games={ds.n_games} features={len(names)} "
          f"(E cols={int(is_E.sum())} F cols={int(is_F.sum())}) train={ds.X_train.shape}\n", flush=True)
    y_val_raw = _to_raw(ds.y_val)

    configs = {
        "base(A-D)": ~(is_E | is_F),              # original feature set
        "+E": ~is_F,                              # add incoming threat
        "+E+F": np.ones(len(names), bool),        # add relative position too
    }

    rows = []
    rows.append(("zero", "-", _per_kind_raw(y_val_raw, np.zeros_like(y_val_raw))))
    for label, keep in configs.items():
        sub = ds if keep.all() else _subset(ds, keep)
        t = time.time()
        _m, gp = gbdt.train_gbdt(sub.flat_train(), sub.y_train, sub.flat_val(), sub.y_val,
                                 params=dict(n_estimators=400))
        rows.append((f"gbdt {label}", f"{int(keep.sum())}c",
                     _per_kind_raw(_to_raw(sub.y_val), _to_raw(gp))))
        pr, yr = seq.train_seq("gru", sub, ships_scale=200.0)   # ÷200 beat ÷600 for neural
        rows.append((f"gru  {label}", f"{int(keep.sum())}c", _per_kind_raw(yr, pr)))
        print(f"  done {label} ({time.time()-t:.0f}s)", flush=True)

    print(f"\n{'model/config':22s} {'cols':>5s} {'ships':>8s} {'planets':>8s} {'prod':>8s}")
    for name, c, k in rows:
        print(f"{name:22s} {c:>5s} {k['ships']:8.2f} {k['planets']:8.3f} {k['prod']:8.3f}")


if __name__ == "__main__":
    main()
