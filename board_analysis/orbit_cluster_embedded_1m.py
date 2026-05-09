#!/usr/bin/env python3

import argparse
import json
import math

import numpy as np

from orbit_cluster import extract_base_features, extract_comet_features


SOURCE_MODEL = '.\\orbit_cluster_model_1m.joblib'
MODEL = {'axis_features': {'comet': ['comet_spawn_count',
                             'total_visible_steps',
                             'mean_visible_steps',
                             'mean_comet_ships',
                             'min_home_comet_dist',
                             'mean_home_comet_dist'],
                   'economy': ['num_groups',
                               'total_prod',
                               'mean_prod',
                               'high_prod_frac',
                               'prod_gini',
                               'total_neutral_ships',
                               'ship_prod_ratio',
                               'near8_mean_ships',
                               'near8_mean_prod',
                               'near8_value'],
                   'orbit': ['angular_velocity',
                             'rotation_period',
                             'rotating_frac',
                             'static_frac',
                             'orbiting_prod_share',
                             'mean_orbital_radius_rotating',
                             'mean_tangential_speed',
                             'min_static_rot_clearance'],
                   'spatial': ['nearest_neutral_dist',
                               'median_neutral_dist',
                               'near4_dist',
                               'near8_dist',
                               'home_enemy_dist',
                               'sun_blocked_frac',
                               'accessible_neutral_count',
                               'planet_density_mean_nearest']},
 'axis_labels': {'economy': {0: 'fortified_medium',
                             1: 'rich_compact',
                             2: 'wide_efficient',
                             3: 'starved_hightax'},
                 'orbit': {0: 'slow_orbit_heavy',
                           1: 'fast_static_leaning',
                           2: 'fast_orbit_heavy',
                           3: 'slow_static_dominant'},
                 'spatial': {0: 'remote_constrained',
                             1: 'wide_open_expansion',
                             2: 'compact_contested',
                             3: 'isolated_sparse_start'}},
 'cluster_centers': {'economy': [[0.13677924582044132,
                                  -0.027130993820299945,
                                  -0.16633460915849457,
                                  -0.12366573364292563,
                                  0.38659241566799296,
                                  0.9009155162365111,
                                  0.6737745500221253,
                                  0.8812421540462784,
                                  -0.15477380391280704,
                                  -0.5553145483857094],
                                 [-0.5491988492801739,
                                  0.6178637373516287,
                                  1.2557103559546599,
                                  1.1429826665732847,
                                  -0.8708529911273012,
                                  -0.4197711922433684,
                                  -0.7358305930622048,
                                  -0.06009766114629388,
                                  1.181525221999947,
                                  0.4861549242975304],
                                 [0.4857213506556693,
                                  0.2433362515079248,
                                  -0.21270379762837546,
                                  -0.18623300917829355,
                                  0.44271296042789743,
                                  -0.3547564522343258,
                                  -0.5579133434287474,
                                  -0.732927419677278,
                                  -0.18186451350727403,
                                  0.5329327984424864],
                                 [-0.2563349172970049,
                                  -1.2674261107142855,
                                  -1.185945022629117,
                                  -1.1321577897728614,
                                  -0.08066118284201172,
                                  -0.07725373128390374,
                                  1.0541978392720255,
                                  0.0946744273324193,
                                  -1.1501560937546285,
                                  -0.8240551250073836]],
                     'orbit': [[-0.9362469683233302,
                                0.931397422573648,
                                0.37392914444151104,
                                -0.3739291444415086,
                                0.26258478254046,
                                0.14379372536447735,
                                -0.8475830384619373,
                                -0.34058347859662036],
                               [0.7562456647175814,
                                -0.7524005823094955,
                                -0.7032581602628901,
                                0.7032581602628928,
                                -0.580458195671343,
                                -0.052396120164659075,
                                0.6863390365040974,
                                0.09988945554553941],
                               [0.8084279223955486,
                                -0.7974595892442886,
                                0.6936921446989545,
                                -0.6936921446989537,
                                0.5653050617702445,
                                0.3342799930999717,
                                0.8820112515633328,
                                -0.39847118689555316],
                               [-0.6241131965456508,
                                0.6057266662664422,
                                -1.3131583286034179,
                                1.3131583286034194,
                                -0.9409793371310576,
                                -1.0533633993552276,
                                -0.9065547786844003,
                                1.6524313377017414]],
                     'spatial': [[0.07260932236059386,
                                  0.4451702945431365,
                                  0.3923331709926387,
                                  1.0475736865940517,
                                  0.4007031307115339,
                                  0.09621942556938864,
                                  -1.049678903436713,
                                  0.7024161830878239],
                                 [-0.31941980336909426,
                                  0.6306398560826889,
                                  -0.3875998255193301,
                                  -0.45464893037678983,
                                  0.7164221295997293,
                                  -0.14948610207460353,
                                  0.7537478341230269,
                                  -0.5961162429364508],
                                 [-0.49470512493552626,
                                  -1.1536466054879053,
                                  -0.5582383458176416,
                                  -0.7083945337487405,
                                  -1.1418507408545215,
                                  0.6712103386326912,
                                  0.16544243661525623,
                                  -0.3872935087921476],
                                 [1.7858492515019802,
                                  0.5336102110890553,
                                  1.6297208031668993,
                                  1.1849944211336247,
                                  0.3692401418379257,
                                  -1.3354715361145608,
                                  -0.6329391898637027,
                                  1.2766925284375408]]},
 'include_comets': False,
 'num_agents': 2,
 'scalers': {'economy': {'mean': [7.1062,
                                  74.85759999999995,
                                  2.6691170238095245,
                                  0.31786861111111137,
                                  0.264826932679241,
                                  670.2036000000003,
                                  10.031662438316339,
                                  24.945749999999997,
                                  2.672612500000001,
                                  0.0062992982619961765],
                         'scale': [1.3458534689928172,
                                   16.62472021539008,
                                   0.5443004094596151,
                                   0.17722703580387242,
                                   0.060735709832472416,
                                   185.6559316236353,
                                   3.302746477746066,
                                   6.812685598389227,
                                   0.6104482880177078,
                                   0.0024797244860316524]},
             'orbit': {'mean': [0.03743939871064221,
                                174.4545190518408,
                                0.3891623412698412,
                                0.6108376587301584,
                                0.37213140675749207,
                                32.66951538498279,
                                1.2232432801992306,
                                8.672177377380375],
                       'scale': [0.007196722051941216,
                                 35.05968087519222,
                                 0.09014201534465772,
                                 0.09014201534465772,
                                 0.11888388229159125,
                                 2.1304412770039876,
                                 0.24948208869031083,
                                 2.0730040519228323]},
             'spatial': {'mean': [13.055763765614154,
                                  62.87341874831136,
                                  18.8777890304056,
                                  27.994413339678886,
                                  88.93899755343237,
                                  0.1644039078327932,
                                  22.0329,
                                  13.048588046975409],
                         'scale': [2.9935790566692404,
                                   7.903783545049734,
                                   4.012169065101556,
                                   5.845619336624227,
                                   20.73548373056928,
                                   0.05012948332210943,
                                   4.489924007152018,
                                   1.7146675355492167]}}}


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

    result = {
        "seed": int(seed),
        "features": row,
        "clusters": {},
        "distances": {},
    }

    for axis, centers in MODEL["cluster_centers"].items():
        features = MODEL["axis_features"][axis]
        mean = np.array(MODEL["scalers"][axis]["mean"], dtype=float)
        scale = np.array(MODEL["scalers"][axis]["scale"], dtype=float)
        x = np.array([row[f] for f in features], dtype=float)
        z = (x - mean) / scale
        centers_arr = np.array(centers, dtype=float)
        squared_distances = np.sum((centers_arr - z) ** 2, axis=1)
        cluster = int(np.argmin(squared_distances))
        result["clusters"][axis] = {
            "cluster": cluster,
            "label": MODEL["axis_labels"].get(axis, {}).get(cluster, f"{axis}_cluster_{cluster}"),
        }
        result["distances"][axis] = {
            str(i): float(d) for i, d in enumerate(squared_distances)
        }

    return result


def print_table(result):
    axes = sorted(result["clusters"].keys())
    print(f"Seed: {result['seed']}")
    print(f"Model source: {SOURCE_MODEL}")
    print()
    print(f"{'Axis':<10} {'Cluster':<8} {'Label'}")
    print(f"{'-' * 10} {'-' * 8} {'-' * 24}")
    for axis in axes:
        cluster = result["clusters"][axis]["cluster"]
        label = result["clusters"][axis]["label"]
        print(f"{axis:<10} {cluster:<8} {label}")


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
