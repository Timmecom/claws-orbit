#!/usr/bin/env python3

import argparse
import json
import sys

import joblib
import numpy as np

import orbit_cluster
from orbit_cluster import AXIS_FEATURES, extract_base_features, extract_comet_features


def install_pickle_compat():
    main_mod = sys.modules["__main__"]
    for name in [
        "train_model",
        "train_model_estimation",
        "classify_seed",
        "export_features",
        "main",
    ]:
        if hasattr(orbit_cluster, name):
            setattr(main_mod, name, getattr(orbit_cluster, name))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--axis", required=True, choices=sorted(AXIS_FEATURES.keys()))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=500)
    parser.add_argument("--format", choices=["table", "json"], default="table")
    args = parser.parse_args()

    install_pickle_compat()
    model = joblib.load(args.model)
    axis = args.axis
    if axis not in model["clusterers"]:
        available = ", ".join(sorted(model["clusterers"].keys()))
        raise ValueError(f"Unknown axis '{axis}'. Available axes: {available}")

    include_comets = bool(model["include_comets"])
    num_agents = int(model["num_agents"])
    features = model["axis_features"][axis]
    clusterer = model["clusterers"][axis]
    centers = clusterer.cluster_centers_

    best = {}
    for seed in range(args.start, args.stop):
        if include_comets:
            row = extract_comet_features(seed, num_agents=num_agents)
        else:
            row, _ = extract_base_features(seed, num_agents=num_agents)
            for name in AXIS_FEATURES["comet"]:
                row[name] = np.nan

        X = np.array([[row[f] for f in features]], dtype=float)
        Z = model["scalers"][axis].transform(X)
        squared_distances = np.sum((centers - Z[0]) ** 2, axis=1)

        for cluster_id, dist in enumerate(squared_distances):
            dist = float(dist)
            prev = best.get(cluster_id)
            if prev is None or dist < prev["distance"]:
                best[cluster_id] = {
                    "seed": int(seed),
                    "distance": dist,
                    "cluster": int(cluster_id),
                    "label": model["axis_labels"].get(axis, {}).get(
                        cluster_id, f"{axis}_cluster_{cluster_id}"
                    ),
                    "features": row,
                }

    result = {
        "axis": axis,
        "model": args.model,
        "seed_range": [int(args.start), int(args.stop - 1)],
        "examples": [best[i] for i in sorted(best.keys())],
    }
    if args.format == "json":
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    print(f"Axis: {result['axis']}")
    print(f"Model: {result['model']}")
    print(f"Seed range: {result['seed_range'][0]} to {result['seed_range'][1]}")
    print()
    axis_features = model["axis_features"][axis]
    header = ["Cluster", "Seed", "Distance", "Label"] + axis_features
    print(" | ".join(f"{col:<20}" for col in header))
    print(" | ".join("-" * 20 for _ in header))
    for example in result["examples"]:
        row = example["features"]
        values = [
            f"{example['cluster']:<20}",
            f"{example['seed']:<20}",
            f"{example['distance']:<20.6f}",
            f"{example['label']:<20}",
        ]
        for feature in axis_features:
            val = row.get(feature, np.nan)
            if isinstance(val, float):
                values.append(f"{val:<20.6g}")
            else:
                values.append(f"{str(val):<20}")
        print(
            " | ".join(values)
        )


if __name__ == "__main__":
    main()
