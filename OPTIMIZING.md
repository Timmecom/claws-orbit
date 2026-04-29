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
