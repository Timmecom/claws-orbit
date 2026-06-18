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
        "home_production",
        "home_near10_total_prod",
        "home_near15_total_prod",
        "home_near10_value",
        "home_near15_value",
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
        "home_is_rotating",
        "home_orbital_radius",
        "home_tangential_speed",
        "home_nearest_orbit_band_clearance",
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
        "home_edge_min_dist",
        "home_edge_max_dist",
        "home_edge_axis_imbalance",
        "home_near10_planet_count",
        "home_near15_planet_count",
        "home_near10_neutral_count",
        "home_near15_neutral_count",
        "home_near15_total_prod",
        "home_near15_total_ships",
        "home_near15_value",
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
        0: "fortified_medium",
        1: "rich_compact",
        2: "wide_efficient",
        3: "starved_hightax",
    },
    "orbit": {
        0: "slow_orbit_heavy",
        1: "fast_static_leaning",
        2: "fast_orbit_heavy",
        3: "slow_static_dominant",
    },
    "spatial": {
        0: "remote_constrained",
        1: "wide_open_expansion",
        2: "compact_contested",
        3: "isolated_sparse_start",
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

    home_x, home_y = planet_xy(home0)
    home_left_dist = home_x
    home_right_dist = BOARD_SIZE - home_x
    home_top_dist = home_y
    home_bottom_dist = BOARD_SIZE - home_y
    home_edge_dists = [
        home_left_dist,
        home_right_dist,
        home_top_dist,
        home_bottom_dist,
    ]
    home_edge_min_dist = min(home_edge_dists)
    home_edge_max_dist = max(home_edge_dists)
    home_edge_axis_imbalance = abs(
        min(home_left_dist, home_right_dist) - min(home_top_dist, home_bottom_dist)
    )

    home_orbital_radius = orbital_radius(home0)
    home_is_rotating = 1.0 if is_rotating(home0) else 0.0
    home_tangential_speed = angular_velocity * home_orbital_radius if home_is_rotating else 0.0
    home_nearest_orbit_band_clearance = 0.0
    home_clearances = []
    for p in planets:
        if p[0] == home0[0]:
            continue
        home_clearances.append(abs(home_orbital_radius - orbital_radius(p)) - home0[4] - p[4])
    if home_clearances:
        home_nearest_orbit_band_clearance = float(np.min(home_clearances))

    neighbors10 = []
    neighbors15 = []
    neutral_neighbors10 = []
    neutral_neighbors15 = []
    for d, p in nearest_planets(home0, [p for p in planets if p[0] != home0[0]], len(planets)):
        if d <= 10.0:
            neighbors10.append((d, p))
            if p[1] == -1:
                neutral_neighbors10.append((d, p))
        if d <= 15.0:
            neighbors15.append((d, p))
            if p[1] == -1:
                neutral_neighbors15.append((d, p))

    def local_value(rows):
        return safe_mean(
            [p[6] / ((p[5] + 1.0) * (d + 1.0)) for d, p in rows],
            default=0.0,
        )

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
        "home_production": float(home0[6]),
        "home_near10_total_prod": float(sum(p[6] for _, p in neutral_neighbors10)),
        "home_near15_total_prod": float(sum(p[6] for _, p in neutral_neighbors15)),
        "home_near10_value": local_value(neutral_neighbors10),
        "home_near15_value": local_value(neutral_neighbors15),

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
        "home_is_rotating": float(home_is_rotating),
        "home_orbital_radius": float(home_orbital_radius),
        "home_tangential_speed": float(home_tangential_speed),
        "home_nearest_orbit_band_clearance": float(home_nearest_orbit_band_clearance),

        # Spatial axis
        "nearest_neutral_dist": float(nearest_dists[0]) if nearest_dists else 0.0,
        "median_neutral_dist": safe_median(nearest_dists),
        "near4_dist": safe_mean([d for d, _ in near4]),
        "near8_dist": safe_mean([d for d, _ in near8]),
        "home_enemy_dist": float(home_enemy_dist),
        "sun_blocked_frac": safe_mean(blocked_flags),
        "accessible_neutral_count": float(sum(1 for b in blocked_flags if b == 0.0)),
        "planet_density_mean_nearest": mean_nearest_neighbor_distance(planets),
        "home_edge_min_dist": float(home_edge_min_dist),
        "home_edge_max_dist": float(home_edge_max_dist),
        "home_edge_axis_imbalance": float(home_edge_axis_imbalance),
        "home_near10_planet_count": float(len(neighbors10)),
        "home_near15_planet_count": float(len(neighbors15)),
        "home_near10_neutral_count": float(len(neutral_neighbors10)),
        "home_near15_neutral_count": float(len(neutral_neighbors15)),
        "home_near15_total_ships": float(sum(p[5] for _, p in neutral_neighbors15)),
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


def active_axes_for(include_comets):
    axes = ["economy", "orbit", "spatial"]
    if include_comets:
        axes.append("comet")
    return axes


def strided_seed_count(start, stop, stride):
    total = stop - start
    if total <= 0:
        return 0
    return math.ceil(total / max(1, stride))


def stratified_seed_sample(start, stop, sample_size, random_state, stride=1):
    total = stop - start
    stride = max(1, int(stride))
    eligible_count = strided_seed_count(start, stop, stride)
    if total <= 0 or eligible_count <= 0:
        return []
    sample_size = min(int(sample_size), eligible_count)
    if sample_size <= 0:
        return []

    rng = np.random.default_rng(random_state)
    edges = np.linspace(0, eligible_count, sample_size + 1, dtype=np.int64)
    indexes = np.empty(sample_size, dtype=np.int64)

    for i in range(sample_size):
        lo = int(edges[i])
        hi = int(edges[i + 1])
        if hi <= lo:
            indexes[i] = min(lo, eligible_count - 1)
        else:
            indexes[i] = rng.integers(lo, hi)

    return (int(start) + indexes * stride).tolist()


def iter_list_batches(values, batch_size):
    for i in range(0, len(values), batch_size):
        yield values[i : i + batch_size]


def new_aggregators(active_axes, k):
    return {
        axis: {
            c: {
                "count": 0,
                "sum": defaultdict(float),
                "sum_sq": defaultdict(float),
            }
            for c in range(k)
        }
        for axis in active_axes
    }


def update_aggregators(aggregators, axis, labels, df, features, k):
    X = df[features].to_numpy(dtype=float)
    counts = np.bincount(labels, minlength=k)
    sums = np.zeros((k, len(features)), dtype=float)
    sum_sqs = np.zeros((k, len(features)), dtype=float)

    for j in range(len(features)):
        values = X[:, j]
        sums[:, j] = np.bincount(labels, weights=values, minlength=k)
        sum_sqs[:, j] = np.bincount(labels, weights=values * values, minlength=k)

    for c in range(k):
        agg = aggregators[axis][c]
        agg["count"] += int(counts[c])
        for j, f in enumerate(features):
            agg["sum"][f] += float(sums[c, j])
            agg["sum_sq"][f] += float(sum_sqs[c, j])


def build_profiles(active_axes, aggregators, args, sample_count=None, represented_count=None):
    profiles = []
    scale = None
    if sample_count and represented_count:
        scale = represented_count / sample_count

    for axis in active_axes:
        for label in range(args.k):
            agg = aggregators[axis][label]
            count = agg["count"]
            row = {
                "axis": axis,
                "cluster": int(label),
                "label": AXIS_LABELS.get(axis, {}).get(label, f"{axis}_cluster_{label}"),
                "count": int(round(count * scale)) if scale else int(count),
            }

            if scale:
                row["sample_count"] = int(count)
                row["estimated_share"] = count / sample_count if sample_count else np.nan
                row["estimated_count"] = int(round(count * scale))

            for f in AXIS_FEATURES[axis]:
                if count:
                    mean = agg["sum"][f] / count
                    row[f] = mean
                    if scale:
                        variance = max(0.0, (agg["sum_sq"][f] / count) - mean * mean)
                        row[f"{f}_stderr"] = math.sqrt(variance / count)
                else:
                    row[f] = np.nan
                    if scale:
                        row[f"{f}_stderr"] = np.nan

            profiles.append(row)

    return pd.DataFrame(profiles)


def make_clusterers(args, active_axes):
    return {
        axis: MiniBatchKMeans(
            n_clusters=args.k,
            batch_size=args.kmeans_batch_size,
            random_state=args.random_state,
            n_init="auto",
            reassignment_ratio=0.01,
        )
        for axis in active_axes
    }


def train_model_estimation(args):
    include_comets = args.include_comets
    active_axes = active_axes_for(include_comets)
    total = args.stop - args.start
    train_population = strided_seed_count(args.start, args.stop, args.train_every)
    profile_population = strided_seed_count(args.start, args.stop, args.profile_every)

    train_count = min(args.estimation_train_samples, train_population)
    profile_count = min(args.estimation_profile_samples, profile_population)

    train_seeds = stratified_seed_sample(
        args.start,
        args.stop,
        train_count,
        args.estimation_seed,
        stride=args.train_every,
    )
    profile_seeds = stratified_seed_sample(
        args.start,
        args.stop,
        profile_count,
        args.estimation_seed + 1,
        stride=args.profile_every,
    )

    print(
        "Estimation mode: "
        f"{len(train_seeds)} training seeds, {len(profile_seeds)} profile seeds "
        f"representing {profile_population} profiled seeds from {total} seeds"
    )

    scalers = {axis: StandardScaler() for axis in active_axes}
    train_batches = []

    print("Pass 1/3: fitting scalers from estimated sample")
    for seeds in tqdm(
        iter_list_batches(train_seeds, args.batch_size),
        total=math.ceil(len(train_seeds) / args.batch_size),
    ):
        df = make_feature_frame(seeds, include_comets=include_comets, num_agents=args.num_agents)
        train_batches.append(df)
        for axis in active_axes:
            X = df[AXIS_FEATURES[axis]].to_numpy(dtype=float)
            scalers[axis].partial_fit(X)

    clusterers = make_clusterers(args, active_axes)

    print("Pass 2/3: fitting MiniBatchKMeans from estimated sample")
    for df in tqdm(train_batches, total=len(train_batches)):
        for axis in active_axes:
            X = df[AXIS_FEATURES[axis]].to_numpy(dtype=float)
            Z = scalers[axis].transform(X)
            clusterers[axis].partial_fit(Z)

    aggregators = new_aggregators(active_axes, args.k)

    print("Pass 3/3: estimating profiles")
    for seeds in tqdm(
        iter_list_batches(profile_seeds, args.batch_size),
        total=math.ceil(len(profile_seeds) / args.batch_size),
    ):
        df = make_feature_frame(seeds, include_comets=include_comets, num_agents=args.num_agents)

        for axis in active_axes:
            features = AXIS_FEATURES[axis]
            X = df[features].to_numpy(dtype=float)
            Z = scalers[axis].transform(X)
            labels = clusterers[axis].predict(Z)
            update_aggregators(aggregators, axis, labels, df, features, args.k)

    profiles_df = build_profiles(
        active_axes,
        aggregators,
        args,
        sample_count=len(profile_seeds),
        represented_count=profile_population,
    )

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
        "estimation": {
            "enabled": True,
            "strategy": "stratified",
            "range_count": int(total),
            "train_population_count": int(train_population),
            "profile_population_count": int(profile_population),
            "train_sample_count": int(len(train_seeds)),
            "profile_sample_count": int(len(profile_seeds)),
            "estimation_seed": int(args.estimation_seed),
        },
    }

    joblib.dump(model, args.model_out)
    profiles_df.to_csv(args.profiles_out, index=False)

    print(f"Saved estimated model: {args.model_out}")
    print(f"Saved estimated profiles: {args.profiles_out}")


def train_model(args):
    include_comets = args.include_comets

    if args.estimation:
        return train_model_estimation(args)

    active_axes = active_axes_for(include_comets)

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

    clusterers = make_clusterers(args, active_axes)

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

    aggregators = new_aggregators(active_axes, args.k)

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
            update_aggregators(aggregators, axis, labels, df, features, args.k)

    profiles_df = build_profiles(active_axes, aggregators, args)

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
            "label": AXIS_LABELS.get(axis, {}).get(label, f"{axis}_cluster_{label}"),
        }
        result["distances"][axis] = {
            str(i): float(d) for i, d in enumerate(squared_distances)
        }

    if getattr(args, "format", "table") == "json":
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    axes = sorted(result["clusters"].keys())
    print(f"Seed: {result['seed']}")
    print()
    print(f"{'Axis':<10} {'Cluster':<8} {'Label'}")
    print(f"{'-' * 10} {'-' * 8} {'-' * 24}")
    for axis in axes:
        cluster = result["clusters"][axis]["cluster"]
        label = result["clusters"][axis]["label"]
        print(f"{axis:<10} {cluster:<8} {label}")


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
    fit.add_argument("--estimation", action="store_true")
    fit.add_argument("--estimation-train-samples", type=int, default=100000)
    fit.add_argument("--estimation-profile-samples", type=int, default=200000)
    fit.add_argument("--estimation-seed", type=int, default=12345)
    fit.add_argument("--random-state", type=int, default=12345)
    fit.add_argument("--model-out", default="orbit_cluster_model.joblib")
    fit.add_argument("--profiles-out", default="orbit_cluster_profiles.csv")
    fit.set_defaults(func=train_model)

    classify = sub.add_parser("classify")
    classify.add_argument("--model", required=True)
    classify.add_argument("--seed", type=int, required=True)
    classify.add_argument("--format", choices=["table", "json"], default="table")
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
