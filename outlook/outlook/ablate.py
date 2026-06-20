"""Feature-group ablation for the 4p outlook model.

Builds the dataset once (cached), then trains the GBDT under leave-one-group-out
configs to measure what each feature group is worth. Judged by RAW MAE per kind
(ships/planets/production), which is independent of the target scaler.

Groups (per design):
    A  economy/resources   B  fleets in flight
    C  global/board spec    D  launch intent

Usage: python -m outlook.outlook.ablate
"""

from __future__ import annotations

import numpy as np

from .config import SCALE_SHIPS, SCALE_PLANETS, SCALE_PRODUCTION
from .datasets import build_dataset
from .features.per_player import GLOBAL_FEATURES
from .models import gbdt

_KIND_SCALE = (SCALE_SHIPS, SCALE_PLANETS, SCALE_PRODUCTION)
_KIND_NAME = ("ships", "planets", "prod")

# faster GBDT for sweeping many configs
SWEEP_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=63)


def _group_of(base_name: str) -> str:
    """Classify one base (per-step) feature column into A/B/C/D."""
    if base_name in GLOBAL_FEATURES:
        return "C"
    rest = base_name.split("_", 1)[1]  # strip "s{slot}_"
    if rest.startswith("flightB_"):
        return "B"
    if rest.startswith("launch_"):
        return "D"
    return "A"


def _flat_group_mask(feature_names: list[str], window: int) -> np.ndarray:
    """Group label for every column of the flattened (window*F) feature vector."""
    base_groups = np.array([_group_of(n) for n in feature_names])
    return np.tile(base_groups, window)   # flatten order is (timestep, feature)


def _per_kind_raw_mae(y_true, y_pred) -> dict[str, float]:
    """Mean raw MAE per kind (averaged over seats)."""
    mae = np.abs(y_pred - y_true).mean(axis=0)        # per target, scaled
    n_targets = len(mae)
    out = {}
    for k in range(3):
        cols = list(range(k, n_targets, 3))           # this kind across seats
        out[_KIND_NAME[k]] = float(np.mean(mae[cols]) * _KIND_SCALE[k])
    return out


def main(mode: str = "4p"):
    ds = build_dataset(mode)
    window = ds.X_train.shape[1]
    flat_groups = _flat_group_mask(ds.feature_names, window)
    Xtr_full, Xva_full = ds.flat_train(), ds.flat_val()
    print(f"mode={mode} games={ds.n_games} train={ds.X_train.shape} "
          f"features(flat)={Xtr_full.shape[1]}")
    sizes = {g: int(np.sum(flat_groups == g)) for g in "ABCD"}
    print(f"flat columns per group: {sizes}\n")

    configs = {
        "full": set(),
        "drop_A": {"A"}, "drop_B": {"B"}, "drop_C": {"C"}, "drop_D": {"D"},
    }

    print(f"{'config':10s} {'#cols':>6s} {'ships':>8s} {'planets':>8s} {'prod':>8s}")
    rows = {}
    for name, drop in configs.items():
        keep = ~np.isin(flat_groups, list(drop)) if drop else np.ones_like(flat_groups, bool)
        Xtr, Xva = Xtr_full[:, keep], Xva_full[:, keep]
        _m, pred = gbdt.train_gbdt(Xtr, ds.y_train, Xva, ds.y_val, params=SWEEP_PARAMS)
        k = _per_kind_raw_mae(ds.y_val, pred)
        rows[name] = k
        print(f"{name:10s} {keep.sum():6d} {k['ships']:8.2f} {k['planets']:8.3f} {k['prod']:8.3f}")

    # delta vs full (positive => dropping that group HURT, i.e. group is useful)
    print("\nimpact of removing each group (raw MAE increase vs full; + = group helps):")
    full = rows["full"]
    for name in ("drop_A", "drop_B", "drop_C", "drop_D"):
        d = {kk: rows[name][kk] - full[kk] for kk in _KIND_NAME}
        print(f"  {name:8s} ships {d['ships']:+7.2f}  planets {d['planets']:+.3f}  prod {d['prod']:+.3f}")


if __name__ == "__main__":
    main()
