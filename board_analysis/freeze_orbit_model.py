#!/usr/bin/env python3

import argparse
import json
import pprint
import sys
from pathlib import Path

import joblib

import orbit_cluster
from orbit_cluster import AXIS_LABELS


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


def freeze_model(model):
    frozen = {
        "include_comets": bool(model["include_comets"]),
        "num_agents": int(model["num_agents"]),
        "axis_features": model["axis_features"],
        "axis_labels": {},
        "scalers": {},
        "cluster_centers": {},
    }

    for axis, features in model["axis_features"].items():
        if axis not in model["clusterers"]:
            continue
        scaler = model["scalers"][axis]
        clusterer = model["clusterers"][axis]
        frozen["axis_labels"][axis] = {
            int(cluster_id): AXIS_LABELS.get(axis, {}).get(cluster_id, f"{axis}_cluster_{cluster_id}")
            for cluster_id in range(len(clusterer.cluster_centers_))
        }
        frozen["scalers"][axis] = {
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
        }
        frozen["cluster_centers"][axis] = clusterer.cluster_centers_.tolist()

    return frozen


def build_script_text(frozen, source_model):
    model_json = pprint.pformat(frozen, sort_dicts=True, width=100)
    source_model_json = repr(source_model)
    return f'''#!/usr/bin/env python3

import argparse
import json
import math

import numpy as np

from orbit_cluster import extract_base_features, extract_comet_features


SOURCE_MODEL = {source_model_json}
MODEL = {model_json}


def classify_seed(seed):
    include_comets = bool(MODEL["include_comets"])
    num_agents = int(MODEL["num_agents"])

    if include_comets:
        row = extract_comet_features(seed, num_agents=num_agents)
    else:
        row, _ = extract_base_features(seed, num_agents=num_agents)
        row["comet_spawn_count"] = math.nan
        row["total_visible_steps"] = math.nan
        row["mean_visible_steps"] = math.nan
        row["mean_comet_ships"] = math.nan
        row["min_home_comet_dist"] = math.nan
        row["mean_home_comet_dist"] = math.nan

    result = {{
        "seed": int(seed),
        "features": row,
        "clusters": {{}},
        "distances": {{}},
    }}

    for axis, centers in MODEL["cluster_centers"].items():
        features = MODEL["axis_features"][axis]
        mean = np.array(MODEL["scalers"][axis]["mean"], dtype=float)
        scale = np.array(MODEL["scalers"][axis]["scale"], dtype=float)
        x = np.array([row[f] for f in features], dtype=float)
        z = (x - mean) / scale
        centers_arr = np.array(centers, dtype=float)
        squared_distances = np.sum((centers_arr - z) ** 2, axis=1)
        cluster = int(np.argmin(squared_distances))
        result["clusters"][axis] = {{
            "cluster": cluster,
            "label": MODEL["axis_labels"].get(axis, {{}}).get(cluster, f"{{axis}}_cluster_{{cluster}}"),
        }}
        result["distances"][axis] = {{
            str(i): float(d) for i, d in enumerate(squared_distances)
        }}

    return result


def print_table(result):
    axes = sorted(result["clusters"].keys())
    print(f"Seed: {{result['seed']}}")
    print(f"Model source: {{SOURCE_MODEL}}")
    print()
    print(f"{{'Axis':<10}} {{'Cluster':<8}} {{'Label'}}")
    print(f"{{'-' * 10}} {{'-' * 8}} {{'-' * 24}}")
    for axis in axes:
        cluster = result["clusters"][axis]["cluster"]
        label = result["clusters"][axis]["label"]
        print(f"{{axis:<10}} {{cluster:<8}} {{label}}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("--format", choices=["table", "json"], default="table")
    args = parser.parse_args()

    result = classify_seed(args.seed)
    if args.format == "json":
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    print_table(result)


if __name__ == "__main__":
    main()
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    install_pickle_compat()
    model = joblib.load(args.model)
    frozen = freeze_model(model)
    out_path = Path(args.out)
    out_path.write_text(build_script_text(frozen, args.model), encoding="utf-8")
    print(f"Saved frozen classifier: {out_path}")


if __name__ == "__main__":
    main()
