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
    """Per-kind MAE averaged over seats. Works for any seat count (12 or 6)."""
    n_out = y_raw.shape[1]
    mae = np.abs(pred_raw - y_raw).mean(axis=0)
    return {_KIND[k]: float(np.mean(mae[range(k, n_out, 3)])) for k in range(3)}


def _zero_baseline(data):
    """Predict-zero per-kind MAE in raw units -- the only metric comparable across
    modes / data scales (absolute MAE moves with the by-game val split)."""
    n_out = data.y_va.shape[1]
    scale = np.array([200, 5, 15] * (n_out // 3), float)
    return _per_kind(data.y_va * scale, np.zeros_like(data.y_va))


def main(limit: int = 300, mode: str = "4p"):
    t = time.time()
    data = build_entity_dataset(mode, limit=limit)
    from .models.entity import train_entity  # torch import deferred to parent
    print(f"games-data built in {time.time()-t:.0f}s  mode={mode} "
          f"train={data.tok_tr.shape} val={data.tok_va.shape}\n", flush=True)

    rows = [("zero", _zero_baseline(data))]
    # reference plateau from prior ablations (4p, container split only)
    if mode == "4p":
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
           batch=512, lr=8e-4, patience=8, workers=None, mode="4p"):
    """Single phys=True run at a larger config to push ships lower."""
    t = time.time()
    data = build_entity_dataset(mode, limit=limit, workers=workers)
    from .models.entity import train_entity  # torch import deferred to parent
    z = _zero_baseline(data)
    print(f"data {data.tok_tr.shape} val {data.tok_va.shape} | mode={mode} d={d_model} "
          f"L={layers} stride={stride} epochs={epochs} games={limit}", flush=True)
    print(f"  RESULT zero baseline         ships {z['ships']:8.2f}  planets {z['planets']:.3f}"
          f"  prod {z['prod']:.3f}", flush=True)
    pred, yraw = train_entity(data, use_phys=True, epochs=epochs, batch=batch, lr=lr,
                              d_model=d_model, layers=layers, nhead=nhead,
                              patience=patience, train_stride=stride)
    k = _per_kind(yraw, pred)
    print(f"  RESULT entity-tf SCALED      ships {k['ships']:8.2f}  planets {k['planets']:.3f}"
          f"  prod {k['prod']:.3f}  ({time.time()-t:.0f}s)", flush=True)


def geo(limit=300, d_model=96, layers=2, nhead=6, stride=3, epochs=30,
        batch=256, lr=1e-3, patience=6, workers=None, mode="4p"):
    """A/B the pairwise-geometry attention bias against the headline small config.

    Same hyper-parameters as ``main``'s phys=True run so the only delta is the
    relative-position geometry bias inside attention. Reports both next to the
    predict-zero baseline + skill (1 - MAE/zero), the only metric comparable
    across modes / data scales. Usage:
        python -m outlook.outlook.exp_entity geo [limit=N] [mode=2p] [stride=2] ...
    """
    data = build_entity_dataset(mode, limit=limit, workers=workers)
    from .models.entity import train_entity  # torch import deferred to parent
    z = _zero_baseline(data)
    print(f"data {data.tok_tr.shape} val {data.tok_va.shape} | mode={mode} d={d_model} "
          f"L={layers} stride={stride} epochs={epochs} games={limit}", flush=True)
    rows = [("zero baseline", z)]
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
    print(f"\n{'model':22s} {'ships':>8s} {'planets':>8s} {'prod':>8s}   skill vs zero")
    for name, k in rows:
        sk = "" if name == "zero baseline" else (
            f"   ships {100*(1-k['ships']/z['ships']):4.0f}%  "
            f"planets {100*(1-k['planets']/z['planets']):4.0f}%  "
            f"prod {100*(1-k['prod']/z['prod']):4.0f}%")
        print(f"{name:22s} {k['ships']:8.2f} {k['planets']:8.3f} {k['prod']:8.3f}{sk}")


def push(limit=300, d_model=96, layers=2, nhead=6, stride=1, epochs=50,
         batch=256, lr=1e-3, patience=8, workers=None, mode="2p", use_geo=1,
         use_phys=1, aux_weight=0.0):
    """Train a SINGLE geo entity-tf at a strong config and report skill vs zero.

    For driving one mode's skill as far as it goes without paying for the geo=0
    baseline each run. ``aux_weight>0`` turns on the Phase-1 launch-targeting
    auxiliary head (per-planet near-term incoming friendly/enemy ships). Usage:
        python -m outlook.outlook.exp_entity push mode=2p stride=1 d_model=128 \
            layers=3 nhead=8 epochs=50 aux_weight=0.3
    """
    data = build_entity_dataset(mode, limit=limit, workers=workers,
                                with_aux=aux_weight > 0)
    from .models.entity import train_entity  # torch import deferred to parent
    z = _zero_baseline(data)
    print(f"data {data.tok_tr.shape} val {data.tok_va.shape} | mode={mode} d={d_model} "
          f"L={layers} h={nhead} stride={stride} epochs={epochs} geo={use_geo} "
          f"phys={use_phys} aux_w={aux_weight} games={limit}", flush=True)
    print(f"  zero baseline  ships {z['ships']:8.2f}  planets {z['planets']:.3f}  "
          f"prod {z['prod']:.3f}", flush=True)
    t = time.time()
    pred, yraw = train_entity(data, use_phys=bool(use_phys), use_geo=bool(use_geo),
                              epochs=epochs, batch=batch, lr=lr, d_model=d_model,
                              layers=layers, nhead=nhead, patience=patience,
                              train_stride=stride, aux_weight=aux_weight)
    k = _per_kind(yraw, pred)
    sk = (f"ships {100*(1-k['ships']/z['ships']):.1f}%  "
          f"planets {100*(1-k['planets']/z['planets']):.1f}%  "
          f"prod {100*(1-k['prod']/z['prod']):.1f}%")
    print(f"  RESULT push ships {k['ships']:8.2f}  planets {k['planets']:.3f}  "
          f"prod {k['prod']:.3f}  ({time.time()-t:.0f}s)", flush=True)
    print(f"  SKILL  {sk}", flush=True)


def _coerce(v):
    """CLI value -> int / float / str (so mode=2p survives, stride=2 -> int)."""
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


if __name__ == "__main__":
    import sys
    fns = {"scaled": scaled, "geo": geo, "push": push}
    if len(sys.argv) > 1 and sys.argv[1] in fns:
        kw = dict(a.split("=") for a in sys.argv[2:])
        fns[sys.argv[1]](**{k: _coerce(v) for k, v in kw.items()})
    else:
        kw = dict(a.split("=") for a in sys.argv[1:])
        main(**{k: _coerce(v) for k, v in kw.items()})
