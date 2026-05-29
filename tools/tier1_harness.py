"""Tier 1 hot-path optimization: parity + benchmark harness.

This is the safety net for the CHECKLIST.md Tier 1 work. The optimizations
(broad-phase, INBOUND_HORIZON cut, compute-once/bucket-by-owner) must NOT change
any observable output. This harness:

  * gen    -- deterministically build representative golden env states
              (early / mid-dense / late, 2p + 4p) and save raw state to JSON.
  * record -- load golden states, compute full V3 observations (all seats) and
              threat-cache parity, save as the frozen baseline (.npz + .json).
  * check  -- recompute against the current build and assert obs bit-equality
              (or within --atol) and threat parity unchanged.
  * bench  -- run debug_bench_v3_components on each golden state and print/save
              per-component timings (the before/after perf numbers).

Golden states are saved once and reloaded via debug_set_state, so check/record
are independent of any RNG or code change -- only `gen` regenerates them.

Usage:
  python tools/tier1_harness.py gen
  python tools/tier1_harness.py record
  python tools/tier1_harness.py check
  python tools/tier1_harness.py bench [--iters N]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "python_version"))

import orbit_wars_rs as ow  # noqa: E402

FIXTURE_DIR = os.path.join(_ROOT, "tests", "fixtures")
STATES_PATH = os.path.join(FIXTURE_DIR, "tier1_golden_states.json")
BASELINE_OBS_PATH = os.path.join(FIXTURE_DIR, "tier1_parity_obs.npz")
BASELINE_META_PATH = os.path.join(FIXTURE_DIR, "tier1_parity_meta.json")
BENCH_PATH = os.path.join(FIXTURE_DIR, "tier1_bench.json")

# (name, num_agents, target_step). Densities are chosen to exercise the
# fleet x planet blowup: ~step 150 is right after the 3rd comet spawn with the
# random-opponent policy producing many simultaneous fleets.
GOLDEN_SPECS = [
    ("p4_early", 4, 30),
    ("p4_mid_dense", 4, 150),
    ("p4_late", 4, 300),
    ("p2_early", 2, 30),
    ("p2_mid_dense", 2, 150),
]


def _rand_actions(rng, num_envs, max_planets):
    a = rng.random((num_envs, max_planets, 3)).astype(np.float32)
    a[..., 0] = (a[..., 0] > 0.4).astype(np.float32)  # launch flag
    a[..., 2] = a[..., 2] * 0.5  # ship fraction
    return np.ascontiguousarray(a)


def _snapshot_env(env, idx):
    return {
        "num_agents": int(env.num_agents),
        "planets": [list(t) for t in env.debug_get_planets(idx)],
        "fleets": [list(t) for t in env.debug_get_fleets(idx)],
        "comets": [
            [list(pids), [[list(pt) for pt in path] for path in paths], int(pidx)]
            for (pids, paths, pidx) in env.debug_get_comets(idx)
        ],
        "angular_velocity": float(env.debug_angular_velocity(idx)),
        "step_count": int(env.debug_step_count(idx)),
        "next_fleet_id": int(env.debug_next_fleet_id(idx)),
        "next_planet_id": int(env.debug_next_planet_id(idx)),
    }


def _load_state(env, idx, st):
    planets = [tuple(p) for p in st["planets"]]
    fleets = [tuple(f) for f in st["fleets"]]
    comets = [
        ([int(x) for x in pids], [[tuple(pt) for pt in path] for path in paths], int(pidx))
        for (pids, paths, pidx) in st["comets"]
    ]
    env.debug_set_state(
        idx,
        planets,
        fleets,
        comets,
        float(st["angular_velocity"]),
        int(st["step_count"]),
        int(st["next_fleet_id"]),
        int(st["next_planet_id"]),
    )


def gen_states():
    os.makedirs(FIXTURE_DIR, exist_ok=True)
    out = {}
    for name, nag, target in GOLDEN_SPECS:
        num_envs = 16
        env = ow.VectorizedOrbitWarsV3(num_envs, nag, 4242, False)
        learners = np.zeros(num_envs, dtype=np.int64)
        env.reset_learners(learners, False)
        mp = env.max_planets
        rng = np.random.default_rng(1000 + target + nag)
        # Pick the env that ends up densest at the target step.
        while env.debug_step_count(0) < target and not env.debug_done(0):
            env.step_compile_train_seated_with_random_opponents(
                _rand_actions(rng, num_envs, mp), learners, None, False
            )
        # choose densest env among those not done
        best_idx, best_fleets = 0, -1
        for i in range(num_envs):
            if env.debug_done(i):
                continue
            nf = len(env.debug_get_fleets(i))
            if nf > best_fleets:
                best_fleets, best_idx = nf, i
        st = _snapshot_env(env, best_idx)
        out[name] = st
        print(
            f"  {name:14s}: agents={nag} step={st['step_count']} "
            f"planets={len(st['planets'])} fleets={len(st['fleets'])}"
        )
    with open(STATES_PATH, "w") as fh:
        json.dump(out, fh)
    print(f"saved golden states -> {STATES_PATH}")


def _load_golden():
    with open(STATES_PATH) as fh:
        return json.load(fh)


def _capture(states):
    """Return (obs_dict, meta_dict). obs keyed '<name>__seat<k>'."""
    obs = {}
    meta = {}
    for name, st in states.items():
        nag = int(st["num_agents"])
        env = ow.VectorizedOrbitWarsV3(1, nag, 0, False)
        _load_state(env, 0, st)
        seat_diffs = []
        for seat in range(nag):
            arr = np.asarray(env.debug_observation(0, seat), dtype=np.float32)
            obs[f"{name}__seat{seat}"] = arr
        parity = env.debug_v3_threat_cache_parity(0)
        meta[name] = {
            "num_agents": nag,
            "step_count": int(st["step_count"]),
            "planets": len(st["planets"]),
            "fleets": len(st["fleets"]),
            "threat_parity_max_abs": float(parity["max_abs"]),
            "threat_parity_checked": int(parity["checked"]),
        }
        seat_diffs  # noqa
    return obs, meta


def record_baseline():
    states = _load_golden()
    obs, meta = _capture(states)
    os.makedirs(FIXTURE_DIR, exist_ok=True)
    np.savez_compressed(BASELINE_OBS_PATH, **obs)
    with open(BASELINE_META_PATH, "w") as fh:
        json.dump(meta, fh, indent=2)
    for name, m in meta.items():
        print(
            f"  {name:14s}: threat_parity_max_abs={m['threat_parity_max_abs']:.3e} "
            f"checks={m['threat_parity_checked']} fleets={m['fleets']}"
        )
    print(f"saved baseline obs -> {BASELINE_OBS_PATH}")
    print(f"saved baseline meta -> {BASELINE_META_PATH}")


def check_baseline(atol=0.0, threat_tol=1e-6):
    """Returns (ok, report_lines). atol=0.0 means exact bit-equality."""
    states = _load_golden()
    obs, meta = _capture(states)
    base = np.load(BASELINE_OBS_PATH)
    with open(BASELINE_META_PATH) as fh:
        base_meta = json.load(fh)
    lines = []
    ok = True
    for key in base.files:
        cur = obs.get(key)
        if cur is None:
            lines.append(f"MISSING obs for {key}")
            ok = False
            continue
        ref = base[key]
        if cur.shape != ref.shape:
            lines.append(f"SHAPE mismatch {key}: {cur.shape} vs {ref.shape}")
            ok = False
            continue
        if atol == 0.0:
            equal = np.array_equal(cur, ref)
            maxd = float(np.max(np.abs(cur.astype(np.float64) - ref.astype(np.float64)))) if not equal else 0.0
        else:
            maxd = float(np.max(np.abs(cur.astype(np.float64) - ref.astype(np.float64))))
            equal = maxd <= atol
        if not equal:
            n_diff = int(np.count_nonzero(cur != ref))
            lines.append(f"OBS DIFF {key}: max|d|={maxd:.3e} n_diff={n_diff}")
            ok = False
    # threat parity must not regress vs the from-scratch reference
    for name, m in meta.items():
        bm = base_meta.get(name, {})
        cur_t = m["threat_parity_max_abs"]
        if cur_t > threat_tol:
            lines.append(
                f"THREAT PARITY {name}: max_abs={cur_t:.3e} > tol={threat_tol:.1e}"
            )
            ok = False
    if ok:
        lines.append(
            "PARITY OK: all obs match baseline"
            + (" (exact)" if atol == 0.0 else f" (atol={atol})")
            + "; threat cache matches reference."
        )
    return ok, lines


def bench(iters=2000, save=False, label=None):
    states = _load_golden()
    comps = [
        "compute_v3_step_caches_ns",
        "compute_v3_step_caches_no_expansions_ns",
        "compute_v3_step_caches_for_player_ns",
        "cache_feature_matrix_ns",
        "cache_threat_cache_ns",
        "cache_quadrant_summary_ns",
        "cache_expansion_ns",
        "write_v3_observation_ns",
        "env_step_noop_ns",
    ]
    results = {}
    for name, st in states.items():
        nag = int(st["num_agents"])
        env = ow.VectorizedOrbitWarsV3(1, nag, 0, False)
        _load_state(env, 0, st)
        d = env.debug_bench_v3_components(iters, 0, 0)
        it = d["iters"]
        row = {k: d[k] / it for k in comps}
        row["fleets"] = d["fleet_count"]
        row["planets"] = d["planet_count"]
        results[name] = row
        print(f"\n=== {name}: fleets={d['fleet_count']} planets={d['planet_count']} step={d['step_count']} ===")
        for k in comps:
            print(f"  {k:42s}: {d[k]/it:10.0f} ns")
    if save:
        os.makedirs(FIXTURE_DIR, exist_ok=True)
        existing = {}
        if os.path.exists(BENCH_PATH):
            with open(BENCH_PATH) as fh:
                existing = json.load(fh)
        existing[label or "baseline"] = {"iters": iters, "results": results}
        with open(BENCH_PATH, "w") as fh:
            json.dump(existing, fh, indent=2)
        print(f"\nsaved bench -> {BENCH_PATH} (label={label or 'baseline'})")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "record", "check", "bench"])
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--atol", type=float, default=0.0)
    ap.add_argument("--save", action="store_true", help="persist bench results to JSON")
    ap.add_argument("--label", type=str, default=None, help="label for saved bench run")
    args = ap.parse_args()
    if args.cmd == "gen":
        gen_states()
    elif args.cmd == "record":
        record_baseline()
    elif args.cmd == "check":
        ok, lines = check_baseline(atol=args.atol)
        for ln in lines:
            print("  " + ln)
        sys.exit(0 if ok else 1)
    elif args.cmd == "bench":
        bench(iters=args.iters, save=args.save, label=args.label)


if __name__ == "__main__":
    main()
