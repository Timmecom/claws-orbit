# Optimizing Orbit Wars Training Throughput

This file tracks profiling work and every measured speed gain.

## Benchmark format

- `bench_wrapper.py` numbers are in env-steps/sec.
- `% gain` is relative to the immediately previous comparable measurement.
- Commands use `.venv\Scripts\python.exe`.

## Baseline

Initial measurements on this branch before the optimization pass:

- `raw, envs=128, agents=4`: `21,276 steps/sec`
- `step_compile, envs=128, agents=4`: `17,782 steps/sec`
- `vecenv[rust_random], envs=128, agents=4`: `16,406 steps/sec`
- `vecenv[None], envs=128, agents=4`: `36,934 steps/sec`

Final measurements after the current pass:

- `raw, envs=128, agents=4`: `60,364 steps/sec`
- `step_compile, envs=128, agents=4`: `38,089 steps/sec`
- `step_compile_train, envs=128, agents=4`: `63,195 steps/sec`
- `vecenv[rust_random], envs=128, agents=4`: `34,119 steps/sec`
- `vecenv[None], envs=128, agents=4`: `58,456 steps/sec`

Representative command set:

```powershell
.venv\Scripts\python.exe python_version/bench_wrapper.py raw --num-envs 128 --n-steps 512 --num-agents 4
.venv\Scripts\python.exe python_version/bench_wrapper.py step_compile --num-envs 128 --n-steps 512 --num-agents 4
.venv\Scripts\python.exe python_version/bench_wrapper.py step_compile_train --num-envs 128 --n-steps 512 --num-agents 4
.venv\Scripts\python.exe python_version/bench_wrapper.py vecenv --num-envs 128 --n-steps 512 --num-agents 4
.venv\Scripts\python.exe python_version/bench_wrapper.py vecenv_none --num-envs 128 --n-steps 512 --num-agents 4
```

## Change Log

| Step | Change | Before | After | Gain |
|---|---|---:|---:|---:|
| 0 | Shared-path baseline capture | `raw 21,276` | `raw 21,276` | `0.0%` |
| 1 | Added benchmark matrix and CPU rollout harness | diagnostics only | diagnostics only | n/a |
| 2 | Reused post-step Rust caches instead of rebuilding them again for obs writes | `step_compile 17,782` | part of final `38,089` | `+114.2%` cumulative |
| 3 | Added `step_compile_train` to skip source/target mask materialization when the VecEnv does not need it | `step_compile 17,782` | `step_compile_train 63,195` | `+255.4%` |
| 4 | Taught the Python VecEnv to call the no-mask Rust fast path and skip `opp_obs` when not needed | `vecenv[None] 36,934` | `vecenv[None] 58,456` | `+58.3%` |
| 5 | Replaced fleet-removal `HashSet` plus repeated fleet-id lookups in Rust step sweeps with index-based bookkeeping | `raw 21,276` | `raw 60,364` | `+183.7%` |
| 6 | Saturated cache counters to observation clip thresholds (`inbound`, `near`, `mid`) | included in final core numbers | included in final core numbers | folded into cumulative |
| 7 | Vectorized the worst Python opponent selectors (`center_obsessed`, `one_ship_enemy`, `one_ship_neutral`, `strongest_enemy_suicide`) | `center_obsessed 1,647` | `center_obsessed 4,186` | `+154.1%` representative |

## Notes

- The current branch regressed in both the raw bench path and the training path, so shared env and Python-boundary costs are the first priority.
- We are not running the real GPU training script during this optimization pass.
- `bench_train_loop.py` shows the CPU-only rollout-shaped loop is now dominated by policy forward, not env stepping:
  - `policy_forward`: about `205 ms/step` (`93.4%`)
  - `env_step`: about `14.3 ms/step` (`6.5%`)
- Scripted-opponent benchmarks are still highly state-dependent because some policies generate very fleet-dense games. The shared env path is much faster now, but those opponents can still drive late-episode slowdown by creating many simultaneous fleets.

## 2026-06-12: V3 cross-step cache memo (P0-1 of PROFILING_400PCT_PLAN.md)

Every V3 `step_compile*` path used to build `compute_v3_step_caches` twice per
step (pre-step for action compile + rule agents, post-step for rewards/obs),
plus a third time on auto-reset — but env state cannot change between two
Python step calls, so step t's post-step (or post-reset) caches are exactly
step t+1's pre-step caches. The vec-env now retains them per env
(`StepCacheMemo` in `lib.rs`), validated by an `EnvStamp` fingerprint
(step_count, episode_seed, next ids, entity counts, done) and explicitly
invalidated by every non-step mutation entry point (`maybe_reset_all`,
`load_states`, `debug_set_state`). Memo hit rate in steady-state training
loops: 99%+ (`debug_step_cache_memo_stats()`).

Interleaved A/B on this 4-core container (memo vs immediately-prior baseline,
two rounds each, 128 envs):

| Bench | baseline | memo | gain |
|---|---:|---:|---:|
| V3 `step_compile_train_seated`, live states | 11.1k / 10.6k fps | 14.4k / 13.0k fps | **+27%** |
| V3 `rule[greedy_expand]`, ~170 avg fleets | 4.78k / 4.81k fps | 6.44k / 6.29k fps | **+33%** |
| V3 `direct_noop`, empty boards | 23.3k / 21.6k fps | 21.4k / 19.6k fps | −8% (see note) |

Verification: bitwise-identical trajectories (sha256 over obs/reward/done for
300 steps × 32 envs) across all rule-opponent paths (penguin, producer,
greedy_expand, bleed_advanced), 4-player multi-rule, and seated split-action
paths; pytest env-suite failures unchanged vs baseline (the few failing
parity fixtures fail identically on the pre-change build).

Notes:
- The same memo was tried on the V1 (`VectorizedOrbitWars`) paths and
  **reverted**: V1's `StepCaches` is cheap enough to rebuild that the memo's
  allocation churn (caches now freed on a different rayon worker than the one
  that allocated them) cost a consistent −17% on `step_compile_train`. The V3
  caches are ~10–30× more expensive, so the win dominates there.
- The −8% on `direct_noop` is the same churn effect on *empty* boards, where
  the saved pre-build is only a few µs. Real training states (planets+fleets
  on the board) are firmly net-positive. A `compute_into`-style buffer reuse
  would recover both this and the V1 case; tracked as follow-up in
  PROFILING_400PCT_PLAN.md.

## 2026-06-13: hoist orbital invariants out of horizon position tables (P1-4)

`predict_target_pos` recomputes a planet's `atan2`/`sqrt` (and, for comets, a
comet-group search) on *every* call. The hot horizon tables call it
`T × n_planets` times for a fixed planet set: the inbound-sweep table in
`compute_step_caches` (`T = INBOUND_HORIZON = 121`), `producer::build_positions`,
and `eval::positions`. Those per-planet invariants are now hoisted once via a
`PlanetMotion` precompute (`OrbitEnv::planet_motion` / `motion_pos`); each time
sample then costs only `cos`/`sin`. `predict_target_pos` itself is rewritten as
`motion_pos(planet_motion(p), t)`, so every other caller is unchanged.

Numerics are preserved exactly — the formula `cos(base_angle + ω·t)` per sample
is kept verbatim (no rotation recurrence, which would drift in float and perturb
inbound counts / obs / rule-agent decisions). Verified two ways:
- `debug_motion_parity()` = **0** bit-mismatches over a sweep of integer *and*
  fractional `t` (0..121.4), comets included, on live mid-game states.
- Full bitwise trajectory parity vs the **pre-optimization** build (sha256 over
  obs/reward/done, all rule opponents + multi-rule + seated, V1 and V3): **PASS**.

Measured impact (interleaved A/B, P0-1 build vs P0-1+P1-4, 2 rounds each;
container under variable load):

| Metric (state: ~24 planets, ~37 fleets) | P0-1 | P0-1+P1-4 |
|---|---:|---:|
| `cache_base` (V2 base cache build) | 158.5 / 147.8 µs | 145.7 / 142.8 µs (**~−6%**) |
| `rule[producer]`, `rule[greedy_expand]` end-to-end | — | within noise |

Honest assessment: smaller than the plan's projection. At mid/high fleet
density the V2 base-cache cost is dominated by the per-fleet inbound *sweep*
(segment math, already trig-light), not the position-table build — so the
hoist's win is largest in high-planet/low-fleet states and is diluted here.
The change is bitwise-safe, removes real redundant `atan2`/`sqrt` work, and
leaves a reusable `PlanetMotion` precompute for later table-sharing/broad-phase
work. The bigger remaining cache cost (the inbound sweep) is a P1-5 target.

