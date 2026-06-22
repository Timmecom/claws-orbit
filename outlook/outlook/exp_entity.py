"""Entity-transformer experiment: can attention over raw planet/fleet tokens
beat the GBDT plateau (~81 ship MAE on 300 games)?

Builds the present-step entity set (cached), trains the transformer with and
without the group-I physics prior, reports RAW per-kind MAE next to the zero
baseline. Usage: python -m outlook.outlook.exp_entity
"""

from __future__ import annotations

import time

import numpy as np

# IMPORTANT: import the cache builder from the torch-free module. On Windows,
# multiprocessing 'spawn' re-imports THIS module in every build worker; if that
# import pulled in torch (via models.entity), all workers would load CUDA at once
# and exhaust the page file (WinError 1455). train_entity (torch) is imported
# lazily inside the run functions, in the parent only, after the build.
from .models.entity_tokens import build_entity_dataset

_KIND = ("ships", "planets", "prod")


def _per_kind(y_raw, pred_raw):
    mae = np.abs(pred_raw - y_raw).mean(axis=0)
    return {_KIND[k]: float(np.mean(mae[range(k, 12, 3)])) for k in range(3)}


def main(limit: int = 300):
    t = time.time()
    data = build_entity_dataset("4p", limit=limit)
    from .models.entity import train_entity  # torch import deferred to parent
    print(f"games-data built in {time.time()-t:.0f}s  train={data.tok_tr.shape} "
          f"val={data.tok_va.shape}\n", flush=True)

    rows = [("zero", _per_kind(data.y_va * np.array([200,5,15]*4, float),
                               np.zeros_like(data.y_va)))]
    # reference plateau from prior ablations
    rows.append(("gbdt +E+F+G+I (ref)", {"ships": 81.04, "planets": 0.729, "prod": 2.122}))

    def show(name, k):
        print(f"  RESULT {name:24s} ships {k['ships']:8.2f}  planets {k['planets']:.3f}  "
              f"prod {k['prod']:.3f}", flush=True)

    for name, k in rows:
        show(name, k)
    for use_phys in (True, False):
        t = time.time()
        pred, yraw = train_entity(data, use_phys=use_phys, epochs=30, batch=512,
                                  d_model=96, layers=2, nhead=6, patience=6,
                                  train_stride=3)
        k = _per_kind(yraw, pred)
        rows.append((f"entity-tf phys={int(use_phys)}", k))
        show(f"entity-tf phys={int(use_phys)}", k)
        print(f"  done phys={use_phys} ({time.time()-t:.0f}s)", flush=True)

    print(f"\n{'model':28s} {'ships':>8s} {'planets':>8s} {'prod':>8s}")
    for name, k in rows:
        print(f"{name:28s} {k['ships']:8.2f} {k['planets']:8.3f} {k['prod']:8.3f}")


def scaled(limit=300, d_model=256, layers=4, nhead=8, stride=1, epochs=50,
           batch=512, lr=8e-4, patience=8, workers=None):
    """Single phys=True run at a larger config to push ships lower."""
    t = time.time()
    data = build_entity_dataset("4p", limit=limit, workers=workers)
    from .models.entity import train_entity  # torch import deferred to parent
    print(f"data {data.tok_tr.shape} val {data.tok_va.shape} | d={d_model} L={layers} "
          f"stride={stride} epochs={epochs} games={limit}", flush=True)
    print(f"  RESULT gbdt +E+F+G+I (ref)  ships    81.04  (entity-tf small 76.58)", flush=True)
    pred, yraw = train_entity(data, use_phys=True, epochs=epochs, batch=batch, lr=lr,
                              d_model=d_model, layers=layers, nhead=nhead,
                              patience=patience, train_stride=stride)
    k = _per_kind(yraw, pred)
    print(f"  RESULT entity-tf SCALED      ships {k['ships']:8.2f}  planets {k['planets']:.3f}"
          f"  prod {k['prod']:.3f}  ({time.time()-t:.0f}s)", flush=True)


def geo(limit=300, d_model=96, layers=2, nhead=6, stride=3, epochs=30,
        batch=256, lr=1e-3, patience=6, workers=None):
    """A/B the pairwise-geometry attention bias against the headline small config.

    Same hyper-parameters as ``main``'s phys=True run so the only delta is the
    relative-position geometry bias inside attention. Reports both next to the
    76.58 baseline. Usage: python -m outlook.outlook.exp_entity geo
    """
    data = build_entity_dataset("4p", limit=limit, workers=workers)
    from .models.entity import train_entity  # torch import deferred to parent
    print(f"data {data.tok_tr.shape} val {data.tok_va.shape} | d={d_model} L={layers} "
          f"stride={stride} epochs={epochs} games={limit}", flush=True)
    print(f"  RESULT gbdt +E+F+G+I (ref)   ships    81.04", flush=True)
    rows = []
    for use_geo in (False, True):
        t = time.time()
        pred, yraw = train_entity(data, use_phys=True, use_geo=use_geo, epochs=epochs,
                                  batch=batch, lr=lr, d_model=d_model, layers=layers,
                                  nhead=nhead, patience=patience, train_stride=stride)
        k = _per_kind(yraw, pred)
        name = f"entity-tf geo={int(use_geo)}"
        rows.append((name, k))
        print(f"  RESULT {name:18s} ships {k['ships']:8.2f}  planets {k['planets']:.3f}"
              f"  prod {k['prod']:.3f}  ({time.time()-t:.0f}s)", flush=True)
    print(f"\n{'model':22s} {'ships':>8s} {'planets':>8s} {'prod':>8s}")
    print(f"{'entity-tf (ref)':22s} {76.58:8.2f} {0.764:8.3f} {2.217:8.3f}")
    for name, k in rows:
        print(f"{name:22s} {k['ships']:8.2f} {k['planets']:8.3f} {k['prod']:8.3f}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "scaled":
        kw = dict(a.split("=") for a in sys.argv[2:])
        scaled(**{k: (int(v) if v.isdigit() else float(v)) for k, v in kw.items()})
    elif len(sys.argv) > 1 and sys.argv[1] == "geo":
        kw = dict(a.split("=") for a in sys.argv[2:])
        geo(**{k: (int(v) if v.isdigit() else float(v)) for k, v in kw.items()})
    else:
        main()
