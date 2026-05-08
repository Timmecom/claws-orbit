#!/usr/bin/env python3

import argparse
import json
import math
import random
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from orbit_wars import (
    BOARD_SIZE,
    CENTER,
    SUN_RADIUS,
    ROTATION_RADIUS_LIMIT,
    COMET_SPAWN_STEPS,
    generate_planets,
    generate_comet_paths,
    point_to_segment_distance,
    distance,
)


AXIS_FEATURES = {
    "economy": [
        "num_groups",
        "total_prod",
        "mean_prod",
        "high_prod_frac",
        "prod_gini",
        "total_neutral_ships",
        "ship_prod_ratio",
        "near8_mean_ships",
        "near8_mean_prod",
        "near8_value",
    ],
    "orbit": [
        "angular_velocity",
        "rotation_period",
        "rotating_frac",
        "static_frac",
        "orbiting_prod_share",
        "mean_orbital_radius_rotating",
        "mean_tangential_speed",
        "min_static_rot_clearance",
    ],
    "spatial": [
        "nearest_neutral_dist",
        "median_neutral_dist",
        "near4_dist",
        "near8_dist",
        "home_enemy_dist",
        "sun_blocked_frac",
        "accessible_neutral_count",
        "planet_density_mean_nearest",
    ],
    "comet": [
        "comet_spawn_count",
        "total_visible_steps",
        "mean_visible_steps",
        "mean_comet_ships",
        "min_home_comet_dist",
        "mean_home_comet_dist",
    ],
}


AXIS_LABELS = {
    "economy": {
        0: "economy_cluster_0",
        1: "economy_cluster_1",
        2: "economy_cluster_2",
        3: "economy_cluster_3",
    },
    "orbit": {
        0: "orbit_cluster_0",
        1: "orbit_cluster_1",
        2: "orbit_cluster_2",
        3: "orbit_cluster_3",
    },
    "spatial": {
        0: "spatial_cluster_0",
        1: "spatial_cluster_1",
        2: "spatial_cluster_2",
        3: "spatial_cluster_3",
    },
    "comet": {
        0: "comet_cluster_0",
        1: "comet_cluster_1",
        2: "comet_cluster_2",
        3: "comet_cluster_3",
    },
}


def gini(values):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return 0.0
    if np.all(values == 0):
        return 0.0
    values = np.sort(values)
    n = len(values)
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * values)) / (n * np.sum(values)) - (n + 1) / n)


def safe_mean(values, default=0.0):
    values = list(values)
    if not values:
        return float(default)
    return float(np.mean(values))


def safe_median(values, default=0.0):
    values = list(values)
    if not values:
        return float(default)
    return float(np.median(values))


def generate_initial_board(seed, num_agents=2):
    """
    Reproduce the environment's initial board generation order:

    1. rng = random.Random(seed)
    2. angular_velocity = rng.uniform(0.025, 0.05)
    3. planets = generate_planets(rng)
    4. home_group = rng.randint(0, num_groups - 1)
    5. assign home planets

    This intentionally does not simulate bot actions.
    """
    rng = random.Random(seed)

    angular_velocity = rng.uniform(0.025, 0.05)
    planets = [list(p) for p in generate_planets(rng)]
    initial_planets = [p.copy() for p in planets]

    num_groups = len(planets) // 4
    home_group = rng.randint(0, num_groups - 1)
    base = home_group * 4

    if num_agents == 2:
        planets[base][1] = 0
        planets[base][5] = 10
        planets[base + 3][1] = 1
        planets[base + 3][5] = 10
    elif num_agents == 4:
        for j in range(4):
            planets[base + j][1] = j
            planets[base + j][5] = 10
    else:
        raise ValueError("num_agents must be 2 or 4")

    return {
        "seed": seed,
        "angular_velocity": angular_velocity,
        "planets": planets,
        "initial_planets": initial_planets,
        "home_group": home_group,
    }


def planet_xy(p):
    return (float(p[2]), float(p[3]))


def orbital_radius(p):
    x, y = planet_xy(p)
    return math.sqrt((x - CENTER) ** 2 + (y - CENTER) ** 2)


def is_rotating(p):
    return orbital_radius(p) + float(p[4]) < ROTATION_RADIUS_LIMIT


def nearest_planets(from_planet, planets, k):
    hx, hy = planet_xy(from_planet)
    rows = []
    for p in planets:
        px, py = planet_xy(p)
        d = math.sqrt((px - hx) ** 2 + (py - hy) ** 2)
        rows.append((d, p))
    rows.sort(key=lambda x: x[0])
    return rows[: min(k, len(rows))]


def sun_blocked(home, target):
    hxy = planet_xy(home)
    txy = planet_xy(target)
    return point_to_segment_distance((CENTER, CENTER), hxy, txy) < SUN_RADIUS


def mean_nearest_neighbor_distance(planets):
    if len(planets) <= 1:
        return 0.0

    nearest = []
    for i, p in enumerate(planets):
        px, py = planet_xy(p)
        best = float("inf")
        for j, q in enumerate(planets):
            if i == j:
                continue
            qx, qy = planet_xy(q)
            d = math.sqrt((qx - px) ** 2 + (qy - py) ** 2)
            best = min(best, d)
        nearest.append(best)

    return float(np.mean(nearest))


def extract_base_features(seed, num_agents=2):
    board = generate_initial_board(seed, num_agents=num_agents)

    planets = board["planets"]
    angular_velocity = board["angular_velocity"]

    home0 = next(p for p in planets if p[1] == 0)
    enemy_homes = [p for p in planets if p[1] not in (-1, 0)]
    enemy_home = enemy_homes[0] if enemy_homes else None

    neutrals = [p for p in planets if p[1] == -1]
    prods = np.array([p[6] for p in planets], dtype=float)
    neutral_prods = np.array([p[6] for p in neutrals], dtype=float)
    neutral_ships = np.array([p[5] for p in neutrals], dtype=float)

    rotating_flags = np.array([1.0 if is_rotating(p) else 0.0 for p in planets])
    orbital_radii = np.array([orbital_radius(p) for p in planets], dtype=float)

    rotating_radii = orbital_radii[rotating_flags == 1.0]
    rotating_prods = prods[rotating_flags == 1.0]

    nearest_all = nearest_planets(home0, neutrals, len(neutrals))
    nearest_dists = [d for d, _ in nearest_all]

    near4 = nearest_all[:4]
    near8 = nearest_all[:8]

    blocked_flags = [1.0 if sun_blocked(home0, p) else 0.0 for p in neutrals]

    if enemy_home is not None:
        home_enemy_dist = distance(planet_xy(home0), planet_xy(enemy_home))
    else:
        home_enemy_dist = 0.0

    static_planets = [p for p in planets if not is_rotating(p)]
    rotating_planets = [p for p in planets if is_rotating(p)]

    static_rot_clearances = []
    for rp in rotating_planets:
        rr = orbital_radius(rp)
        for sp in static_planets:
            sr = orbital_radius(sp)
            # Gap between circular orbital bands, excluding planet radii.
            static_rot_clearances.append(abs(rr - sr) - rp[4] - sp[4])

    total_prod = float(np.sum(prods))
    neutral_prod = float(np.sum(neutral_prods))
    total_neutral_ships = float(np.sum(neutral_ships))

    near8_value_terms = []
    for d, p in near8:
        near8_value_terms.append(p[6] / ((p[5] + 1.0) * (d + 1.0)))

    features = {
        "seed": int(seed),
        "num_planets": int(len(planets)),
        "num_groups": float(len(planets) / 4.0),

        # Economy axis
        "total_prod": total_prod,
        "mean_prod": float(np.mean(prods)),
        "high_prod_frac": float(np.mean(prods >= 4)),
        "prod_gini": gini(prods),
        "total_neutral_ships": total_neutral_ships,
        "ship_prod_ratio": total_neutral_ships / max(neutral_prod, 1.0),
        "near8_mean_ships": safe_mean([p[5] for _, p in near8]),
        "near8_mean_prod": safe_mean([p[6] for _, p in near8]),
        "near8_value": safe_mean(near8_value_terms),

        # Orbit axis
        "angular_velocity": float(angular_velocity),
        "rotation_period": float((2.0 * math.pi) / angular_velocity),
        "rotating_frac": float(np.mean(rotating_flags)),
        "static_frac": float(1.0 - np.mean(rotating_flags)),
        "orbiting_prod_share": float(np.sum(rotating_prods) / max(total_prod, 1.0)),
        "mean_orbital_radius_rotating": safe_mean(rotating_radii),
        "mean_tangential_speed": safe_mean(angular_velocity * rotating_radii),
        "min_static_rot_clearance": (
            float(np.min(static_rot_clearances)) if static_rot_clearances else 0.0
        ),

        # Spatial axis
        "nearest_neutral_dist": float(nearest_dists[0]) if nearest_dists else 0.0,
        "median_neutral_dist": safe_median(nearest_dists),
        "near4_dist": safe_mean([d for d, _ in near4]),
        "near8_dist": safe_mean([d for d, _ in near8]),
        "home_enemy_dist": float(home_enemy_dist),
        "sun_blocked_frac": safe_mean(blocked_flags),
        "accessible_neutral_count": float(sum(1 for b in blocked_flags if b == 0.0)),
        "planet_density_mean_nearest": mean_nearest_neighbor_distance(planets),
    }

    return features, board


def extract_comet_features(seed, num_agents=2, comet_speed=4.0):
    base_features, board = extract_base_features(seed, num_agents=num_agents)

    initial_planets = [p.copy() for p in board["initial_planets"]]
    angular_velocity = board["angular_velocity"]
    planets = board["planets"]
    home0 = next(p for p in planets if p[1] == 0)
    home_xy = planet_xy(home0)

    successful_groups = 0
    visible_lengths = []
    comet_ships_list = []
    home_distances = []

    # Spawn intervals are 100 turns apart, while valid visible comet length is 5..40,
    # so previous comets are expired before the next spawn.
    for spawn_step in COMET_SPAWN_STEPS:
        comet_rng = random.Random(f"orbit_wars-comet-{seed}-{spawn_step}")

        paths = generate_comet_paths(
            initial_planets=initial_planets,
            angular_velocity=angular_velocity,
            spawn_step=spawn_step,
            comet_planet_ids=set(),
            comet_speed=comet_speed,
            rng=comet_rng,
        )

        if not paths:
            continue

        successful_groups += 1
        visible_lengths.append(len(paths[0]))

        comet_ships = min(
            comet_rng.randint(1, 99),
            comet_rng.randint(1, 99),
            comet_rng.randint(1, 99),
            comet_rng.randint(1, 99),
        )
        comet_ships_list.append(comet_ships)

        for path in paths:
            for x, y in path:
                home_distances.append(distance(home_xy, (x, y)))

    comet_features = {
        "comet_spawn_count": float(successful_groups),
        "total_visible_steps": float(np.sum(visible_lengths)) if visible_lengths else 0.0,
        "mean_visible_steps": safe_mean(visible_lengths),
        "mean_comet_ships": safe_mean(comet_ships_list),
        "min_home_comet_dist": float(np.min(home_distances)) if home_distances else 999.0,
        "mean_home_comet_dist": safe_mean(home_distances, default=999.0),
    }

    base_features.update(comet_features)
    return base_features


def iter_seed_batches(start, stop, batch_size):
    seed = start
    while seed < stop:
        end = min(seed + batch_size, stop)
        yield range(seed, end)
        seed = end


def make_feature_frame(seeds, include_comets, num_agents):
    rows = []
    for seed in seeds:
        if include_comets:
            row = extract_comet_features(seed, num_agents=num_agents)
        else:
            row, _ = extract_base_features(seed, num_agents=num_agents)

            # Fill comet fields so DataFrame schema is stable.
            for name in AXIS_FEATURES["comet"]:
                row[name] = np.nan

        rows.append(row)
    return pd.DataFrame(rows)


def train_model(args):
    include_comets = args.include_comets

    active_axes = ["economy", "orbit", "spatial"]
    if include_comets:
        active_axes.append("comet")

    scalers = {axis: StandardScaler() for axis in active_axes}

    total = args.stop - args.start

    print("Pass 1/3: fitting scalers")
    for seeds in tqdm(
        iter_seed_batches(args.start, args.stop, args.batch_size),
        total=math.ceil(total / args.batch_size),
    ):
        seeds = list(seeds)
        if args.train_every > 1:
            seeds = [s for s in seeds if (s - args.start) % args.train_every == 0]
        if not seeds:
            continue

        df = make_feature_frame(seeds, include_comets=include_comets, num_agents=args.num_agents)

        for axis in active_axes:
            X = df[AXIS_FEATURES[axis]].to_numpy(dtype=float)
            scalers[axis].partial_fit(X)

    clusterers = {
        axis: MiniBatchKMeans(
            n_clusters=args.k,
            batch_size=args.kmeans_batch_size,
            random_state=args.random_state,
            n_init="auto",
            reassignment_ratio=0.01,
        )
        for axis in active_axes
    }

    print("Pass 2/3: fitting MiniBatchKMeans")
    for seeds in tqdm(
        iter_seed_batches(args.start, args.stop, args.batch_size),
        total=math.ceil(total / args.batch_size),
    ):
        seeds = list(seeds)
        if args.train_every > 1:
            seeds = [s for s in seeds if (s - args.start) % args.train_every == 0]
        if not seeds:
            continue

        df = make_feature_frame(seeds, include_comets=include_comets, num_agents=args.num_agents)

        for axis in active_axes:
            X = df[AXIS_FEATURES[axis]].to_numpy(dtype=float)
            Z = scalers[axis].transform(X)
            clusterers[axis].partial_fit(Z)

    aggregators = {
        axis: {
            c: {
                "count": 0,
                "sum": defaultdict(float),
            }
            for c in range(args.k)
        }
        for axis in active_axes
    }

    print("Pass 3/3: assigning seeds and building profiles")
    for seeds in tqdm(
        iter_seed_batches(args.start, args.stop, args.batch_size),
        total=math.ceil(total / args.batch_size),
    ):
        seeds = list(seeds)
        if args.profile_every > 1:
            seeds = [s for s in seeds if (s - args.start) % args.profile_every == 0]
        if not seeds:
            continue

        df = make_feature_frame(seeds, include_comets=include_comets, num_agents=args.num_agents)

        for axis in active_axes:
            features = AXIS_FEATURES[axis]
            X = df[features].to_numpy(dtype=float)
            Z = scalers[axis].transform(X)
            labels = clusterers[axis].predict(Z)

            for label, (_, row) in zip(labels, df.iterrows()):
                agg = aggregators[axis][int(label)]
                agg["count"] += 1
                for f in features:
                    agg["sum"][f] += float(row[f])

    profiles = []
    for axis in active_axes:
        for label in range(args.k):
            agg = aggregators[axis][label]
            count = agg["count"]

            row = {
                "axis": axis,
                "cluster": int(label),
                "label": AXIS_LABELS.get(axis, {}).get(label, f"{axis}_cluster_{label}"),
                "count": int(count),
            }

            for f in AXIS_FEATURES[axis]:
                row[f] = agg["sum"][f] / count if count else np.nan

            profiles.append(row)

    profiles_df = pd.DataFrame(profiles)

    model = {
        "k": args.k,
        "num_agents": args.num_agents,
        "include_comets": include_comets,
        "axis_features": AXIS_FEATURES,
        "axis_labels": AXIS_LABELS,
        "scalers": scalers,
        "clusterers": clusterers,
        "profiles": profiles_df,
        "fit_config": vars(args),
    }

    joblib.dump(model, args.model_out)
    profiles_df.to_csv(args.profiles_out, index=False)

    print(f"Saved model: {args.model_out}")
    print(f"Saved profiles: {args.profiles_out}")


def classify_seed(args):
    model = joblib.load(args.model)

    include_comets = bool(model["include_comets"])
    num_agents = int(model["num_agents"])

    if include_comets:
        row = extract_comet_features(args.seed, num_agents=num_agents)
    else:
        row, _ = extract_base_features(args.seed, num_agents=num_agents)
        for name in AXIS_FEATURES["comet"]:
            row[name] = np.nan

    result = {
        "seed": int(args.seed),
        "features": row,
        "clusters": {},
        "distances": {},
    }

    for axis, clusterer in model["clusterers"].items():
        features = model["axis_features"][axis]
        X = np.array([[row[f] for f in features]], dtype=float)
        Z = model["scalers"][axis].transform(X)

        centers = clusterer.cluster_centers_
        squared_distances = np.sum((centers - Z[0]) ** 2, axis=1)
        label = int(np.argmin(squared_distances))

        result["clusters"][axis] = {
            "cluster": label,
            "label": model["axis_labels"].get(axis, {}).get(label, f"{axis}_cluster_{label}"),
        }
        result["distances"][axis] = {
            str(i): float(d) for i, d in enumerate(squared_distances)
        }

    print(json.dumps(result, indent=2, sort_keys=True))


def export_features(args):
    rows = []
    for seeds in tqdm(
        iter_seed_batches(args.start, args.stop, args.batch_size),
        total=math.ceil((args.stop - args.start) / args.batch_size),
    ):
        df = make_feature_frame(
            list(seeds),
            include_comets=args.include_comets,
            num_agents=args.num_agents,
        )
        rows.append(df)

    out = pd.concat(rows, ignore_index=True)
    out.to_csv(args.out, index=False)
    print(f"Saved features: {args.out}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    fit = sub.add_parser("fit")
    fit.add_argument("--start", type=int, default=0)
    fit.add_argument("--stop", type=int, required=True)
    fit.add_argument("--batch-size", type=int, default=2048)
    fit.add_argument("--kmeans-batch-size", type=int, default=8192)
    fit.add_argument("--k", type=int, default=4)
    fit.add_argument("--num-agents", type=int, default=2)
    fit.add_argument("--include-comets", action="store_true")
    fit.add_argument("--train-every", type=int, default=1)
    fit.add_argument("--profile-every", type=int, default=1)
    fit.add_argument("--random-state", type=int, default=12345)
    fit.add_argument("--model-out", default="orbit_cluster_model.joblib")
    fit.add_argument("--profiles-out", default="orbit_cluster_profiles.csv")
    fit.set_defaults(func=train_model)

    classify = sub.add_parser("classify")
    classify.add_argument("--model", required=True)
    classify.add_argument("--seed", type=int, required=True)
    classify.set_defaults(func=classify_seed)

    export = sub.add_parser("export-features")
    export.add_argument("--start", type=int, default=0)
    export.add_argument("--stop", type=int, required=True)
    export.add_argument("--batch-size", type=int, default=2048)
    export.add_argument("--num-agents", type=int, default=2)
    export.add_argument("--include-comets", action="store_true")
    export.add_argument("--out", default="orbit_features.csv")
    export.set_defaults(func=export_features)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()