from __future__ import annotations

import json
from pathlib import Path

import joblib


MODEL_PATH = Path(__file__).with_name("orbit_cluster_model_1m.joblib")
OUT_PATH = Path(__file__).with_name("orbit_cluster_centroids.json")


def _extract_centers(model):
    if hasattr(model, "cluster_centers_"):
        return model.cluster_centers_.tolist()
    if isinstance(model, dict):
        return {k: _extract_centers(v) for k, v in model.items() if hasattr(v, "cluster_centers_") or isinstance(v, dict)}
    centers = {}
    for name in ("economy", "orbit", "spatial"):
        obj = getattr(model, name, None)
        if obj is not None and hasattr(obj, "cluster_centers_"):
            centers[name] = obj.cluster_centers_.tolist()
    return centers


def main() -> None:
    model = joblib.load(MODEL_PATH)
    centers = _extract_centers(model)
    OUT_PATH.write_text(json.dumps(centers, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
