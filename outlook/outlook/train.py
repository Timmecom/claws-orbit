"""Train + evaluate the outlook regressors against the naive baselines.

Reports each model's validation loss both in SCALED units (what the model
optimises) and RAW units (ships/planets/production -- interpretable), plus the
aggregate. Usage:

    python -m outlook.outlook.train --mode 4p
"""

from __future__ import annotations

import argparse

import numpy as np
from sklearn.linear_model import Ridge

from .config import SCALE_SHIPS, SCALE_PLANETS, SCALE_PRODUCTION
from .datasets import build_dataset
from .models import baselines, gbdt

_KIND_SCALE = (SCALE_SHIPS, SCALE_PLANETS, SCALE_PRODUCTION)


def _raw_scales(n_targets: int) -> np.ndarray:
    """Per-target multiplier to convert scaled error back to raw units."""
    return np.array([_KIND_SCALE[t % 3] for t in range(n_targets)], dtype=np.float64)


def _metrics(y_true, y_pred):
    err = y_pred - y_true
    mae = np.abs(err).mean(axis=0)            # per-target, scaled
    rmse = np.sqrt((err ** 2).mean(axis=0))
    return mae, rmse


def _report(name, y_true, y_pred, target_names, raw_scale):
    mae, rmse = _metrics(y_true, y_pred)
    raw_mae = mae * raw_scale
    print(f"\n=== {name} ===")
    print(f"  aggregate: scaled MAE {mae.mean():.4f} | scaled RMSE {rmse.mean():.4f}")
    print(f"  {'target':12s} {'sMAE':>7s} {'sRMSE':>7s} {'rawMAE':>8s}")
    for j, nm in enumerate(target_names):
        print(f"  {nm:12s} {mae[j]:7.3f} {rmse[j]:7.3f} {raw_mae[j]:8.2f}")
    return mae.mean()


def main(mode: str = "4p"):
    print(f"building dataset for mode={mode} ...")
    ds = build_dataset(mode)
    print(f"games={ds.n_games} (val={ds.n_games_val}) | "
          f"train={ds.X_train.shape} val={ds.X_val.shape} targets={len(ds.target_names)}")

    raw_scale = _raw_scales(len(ds.target_names))
    Xtr, Xva = ds.flat_train(), ds.flat_val()
    ytr, yva = ds.y_train, ds.y_val

    results = {}
    results["zero"] = _report("zero", yva, baselines.zero_baseline(yva.shape),
                              ds.target_names, raw_scale)
    results["mean"] = _report("mean", yva,
                              baselines.mean_baseline(ytr, len(yva)),
                              ds.target_names, raw_scale)
    results["trend"] = _report("trend (persistence)", yva,
                               baselines.trend_baseline(ds.X_val, ds.feature_names, len(ds.target_names)),
                               ds.target_names, raw_scale)

    ridge = Ridge(alpha=10.0).fit(Xtr, ytr)
    results["ridge"] = _report("ridge", yva, ridge.predict(Xva), ds.target_names, raw_scale)

    print("\ntraining LightGBM (one model per target) ...")
    _models, gpred = gbdt.train_gbdt(Xtr, ytr, Xva, yva)
    results["gbdt"] = _report("lightgbm", yva, gpred, ds.target_names, raw_scale)

    print("\n================ SUMMARY (aggregate scaled MAE) ================")
    for k, v in sorted(results.items(), key=lambda kv: kv[1]):
        print(f"  {k:10s} {v:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="4p")
    args = ap.parse_args()
    main(args.mode)
