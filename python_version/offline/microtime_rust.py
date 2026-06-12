"""Decompose the Rust extractor's per-step cost into the ops it calls, to find
the next bottleneck. No recompile: times the public debug_* methods on a
realistic (heavy 4p) replay state.

Per step the extractor does: debug_set_state(step0)  [recomputes board_spec],
debug_set_state(stepN) [no board_spec], compute caches + write obs per seat.
"""
from __future__ import annotations
import argparse, json, time
import numpy as np
import orbit_wars_rs as R
from offline.replay_codec import decode_state_from_obs, _global_obs

OBS = R.V3_OBS_DIM


def tuples(planets):  # (id,owner,x,y,radius,ships,prod,init_x,init_y,is_comet)
    return [tuple(p) for p in planets]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--iters", type=int, default=2000)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.manifest, encoding="utf-8") if l.strip()]
    # pick the heaviest 4p episode, a mid-game step (most planets/fleets)
    files = {}
    for r in rows:
        files.setdefault(r["file"], r["num_agents"])
    fp = next((f for f, na in files.items() if na == 4), list(files)[0])
    na = files[fp]
    steps = json.load(open(fp, encoding="utf-8"))["steps"]
    # choose a step with many fleets
    best_i, best_f = 1, -1
    for i in range(1, len(steps)):
        fl = len(_global_obs(steps[i - 1]).get("fleets") or [])
        if fl > best_f:
            best_f, best_i = fl, i
    st = decode_state_from_obs(_global_obs(steps[best_i - 1]), prior_num_agents=na)
    st.num_agents = na
    P = len(st.planet_rows)
    print(f"episode num_agents={na}, step={best_i-1}, planets={P}, fleets={best_f}")

    env = R.VectorizedOrbitWarsV3(1, na, 0, False)
    init = tuples(st.initial_planets)
    real = tuples(st.planets)
    fleets = [tuple(f) for f in st.fleets]
    comets = st.comets

    def timeit(fn, n):
        fn()  # warm
        t = time.perf_counter()
        for _ in range(n):
            fn()
        return (time.perf_counter() - t) / n * 1e6  # us

    n = args.iters
    t_step0 = timeit(lambda: env.debug_set_state(0, init, [], [], st.angular_velocity, 0, 0, len(init)), n)
    # establish board spec once, then time stepN sets
    env.debug_set_state(0, init, [], [], st.angular_velocity, 0, 0, len(init))
    t_stepN = timeit(lambda: env.debug_set_state(0, real, fleets, comets, st.angular_velocity,
                                                 st.step_count, st.next_fleet_id, st.next_planet_id), n)
    t_obs1 = timeit(lambda: env.debug_observation(0, 0), n)
    has_all = hasattr(env, "debug_all_v3_observations")
    t_obsall = timeit(lambda: env.debug_all_v3_observations(0), n) if has_all else float("nan")

    board_spec = max(t_step0 - t_stepN, 0.0)
    print(f"\nper-call (us), heavy 4p state:")
    print(f"  set_state step0 (incl board_spec): {t_step0:8.1f}")
    print(f"  set_state stepN (no board_spec):   {t_stepN:8.1f}")
    print(f"  => board_spec recompute alone:     {board_spec:8.1f}")
    print(f"  debug_observation (caches+1 write):{t_obs1:8.1f}")
    if has_all:
        print(f"  debug_all_v3_observations (na obs):{t_obsall:8.1f}")
    # per-step extractor cost model (current): step0 + stepN + all_obs
    cur = t_step0 + t_stepN + (t_obsall if has_all else na * t_obs1)
    # hoisted: stepN + all_obs (board_spec computed once/episode)
    hoisted = t_stepN + (t_obsall if has_all else na * t_obs1)
    print(f"\nper-step model: current={cur:.1f}us  board-spec-hoisted={hoisted:.1f}us  "
          f"=> {100*(cur-hoisted)/cur:.0f}% of per-step set+obs removed")


if __name__ == "__main__":
    main()
