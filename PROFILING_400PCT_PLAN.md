# Profiling Report & 400%+ Speed Plan

Date: 2026-06-12 · Branch: `claude/profile-database-code-perf-54uzjj`
Machine: 4-core Linux container, Python 3.11, rustc 1.94.1, release build (`opt-level=3`, `lto=thin`, `codegen-units=1`).

This pass profiled the whole Rust core end-to-end: the V1/V3 environments (`src/env.rs`,
`src/env_v3.rs`), step caching, `step_compile*` paths (`src/lib.rs`), the evaluation
functions (`src/eval.rs`), MCTS (`src/mcts.rs`), and the Rust rule agents — with focus on
`penguin` and `producer` (`src/rule_agents/`). Numbers below are measured on this machine
with the repo's own harnesses (`bench_wrapper.py`, `bench_v3_env.py` `components_live` /
`rule` / `rule_isolated`) plus a direct `debug_advanced_eval` timing script. Absolute
numbers scale with cores; the *ratios* are what matter.

---

## 1. Measured baselines

### End-to-end throughput (env-steps/sec, 128 envs)

| Path | Config | steps/sec | µs (wall)/env-step |
|---|---|---:|---:|
| V1 `raw` | 2 agents | 96,790 | 10.3 |
| V1 `step_compile` | 2 agents | 91,579 | 10.9 |
| V1 `step_compile_train` | 2 agents | 119,375 | 8.4 |
| V1 `raw` | 4 agents | 72,961 | 13.7 |
| V3 `direct_noop` (empty boards) | 2 players | 25,025 | 40.0 |
| V3 + rule `producer` (live) | 2 players | 5,236 | 191 |
| V3 + rule `penguin` (live) | 2 players | 4,694 | 213 |
| V3 + rule `greedy_expand` (live, ~209 fleets avg) | 2 players | 3,743 | 267 |
| V3 + rule `bleed_advanced` (live) | 2 players | 2,670 | 375 |

Scaling 128 → 1024 envs is flat (V1 96.7k, V3 26.5k) — fully CPU-bound, rayon already
saturates all cores. There is no free capacity; every gain must come from doing less work
per env-step.

### V3 per-component cost (live mid-game state: 24 planets, 37 fleets, per env)

`bench_v3_env.py components_live`:

| Component | µs/call | Notes |
|---|---:|---|
| **`compute_v3_step_caches` (full)** | **155.2** | called **2×/step** (pre+post), 3× on reset |
| └ `cache_base` = V2 `compute_step_caches()` | 82.1 | inbound sweep + horizon table + density |
| └ `cache_expansion` | 27.4 | all-seat expansion candidates |
| └ quadrant / threat / feature matrix | ~11.6 | |
| `compute_v3_step_caches_for_player` | 131.2 | single-seat variant |
| `write_v3_observation` | 13.0 | × num written seats |
| `compile_v3_action_row` | 0.1 | negligible |
| **`env.step()` physics (noop)** | **5.1** | **the actual game is ~3% of the step budget** |

Counter estimates per step at this state: ~2,600 planet-pair scans, ~4,100 fleet scans,
~35 route solves (`atan2`) — almost all of it in cache builds, not physics.

### Rule agents, isolated `act()` (`rule_isolated`, 16 envs × 64 steps, 2P)

| Agent | µs/act | vs physics step |
|---|---:|---:|
| `producer` | 82.5 | 16× |
| `penguin` | 35.5 | 7× |
| `bleed_advanced` (quiet state) | 2.6 | 0.5× (state-dependent, ≫ in dense states) |
| `greedy_expand` | 0.1 | — |

### Evaluation functions (realistic mid-game: 20 planets, 172 fleets)

| Function | ms/call | vs physics step |
|---|---:|---:|
| `advanced_eval` (1 player, incl. per-player caches) | 3.31 | ~650× |
| `advanced_eval_all` (all players) | 3.30 | ~650× |

`mcts.rs::candidate_observations` runs `advanced_eval` per candidate (~20 candidates) plus
env clones and rollouts → **~70–100 ms per MCTS decision**. This is the inference/win-value
data-generation bottleneck (`v32_candidate_observations`, arena lookahead, weight tuning).

### Compiler flags

`RUSTFLAGS="-C target-cpu=native"`: V3 noop 25.0k → 28.9k fps (**+15%**), V1 unchanged.
Free win for any machine where the wheel is built locally (A100 trainer boxes qualify).

---

## 2. Where the time actually goes

A V3 training env-step with one rule opponent costs roughly (per env, mid-game):

```
pre  compute_v3_step_caches   155 µs   ███████████████████  ~40%
rule agent act (producer)      82 µs   ██████████           ~21%
env.step() physics              5 µs   ▌                     ~1%
post compute_v3_step_caches   155 µs   ███████████████████  ~40%
write_v3_observation (1–2×)    13–26 µs ██                   ~4%
action compile + PyO3 boundary  <2 µs
```

**~80% of the budget is computing the same caches twice on (mostly) the same state, and
~95%+ of all work is bookkeeping around a 5 µs physics step.** That is the headroom that
makes 400% realistic.

Key structural findings (file:line):

1. **Double cache build per step** — every `step_compile_train_seated*` path does
   `pre_caches = env.compute_v3_step_caches(board_spec)` before stepping and
   `post_caches = ...` after (e.g. `src/lib.rs:3562/3615`, `4620/4653`, `4915/4956`,
   `5250/5308`), plus a third on auto-reset. But between two Python `step` calls the env
   state does not change ⇒ **step t's post-caches are byte-identical to step t+1's
   pre-caches.** Nothing caches them across the call boundary.

2. **All-seat expansion candidates always computed** — `compute_v3_step_caches`
   (`src/env_v3.rs:1151`) hardcodes `expansion_mask = [true; 4]`. The expansion block costs
   27 µs (+feature matrix loops at `env_v3.rs:1393–1436` are O(seats × P × (M+F))), yet
   opponent seats only need it when opponent V3 obs are actually written
   (`return_opp_obs=False` in the main training runs).

3. **`predict_target_pos` trig storm** — `src/env.rs:2068` does sqrt+atan2+sin+cos per
   call. `compute_step_caches` calls it `(INBOUND_HORIZON=120 +1) × n_planets` times per
   build (`env.rs:1402–1420`) to tabulate future planet positions; `producer`'s
   `build_positions` (`src/rule_agents/producer.rs:276`) **rebuilds the same table again**
   (h=18 × P) on every `act()`, as do `penguin`'s position predictions and eval's
   `positions()` (`src/eval.rs:258`). Planet orbits are uniform circular motion: radius and
   angular step are constants, so the whole table can be generated with one
   sin/cos per planet and a 2×2 rotation recurrence (4 mul + 2 add per sample), and shared.

4. **Physics step is O(F×P) without broad phase** — `env.rs:902–926` tests every fleet's
   swept segment against every planet via `swept_pair_hit`, while the cache builder right
   next door already maintains per-planet horizon AABBs + a bitmask broad phase
   (`env.rs:1455–1484`). In fleet-dense states (`greedy_expand`: avg 209, max 618 fleets)
   this is ~15k swept tests/step and is why dense games run at 3.7k fps.

5. **Linear ID lookups + per-step allocs in `step()`** — `planets.iter().position(|p| p.id == fid)`
   per action (`env.rs:765`) and per comet planet (`env.rs:855`); `combat_lists:
   Vec<Vec<Fleet>>` freshly allocated and `Fleet`s **cloned** into it every step
   (`env.rs:878,904`); `alive: HashSet` per step for termination (`env.rs:1033`); `removed:
   vec![bool]` + `new_positions: Vec` per step (`env.rs:882–885`). All replaceable with an
   id→idx LUT and reusable scratch buffers on `OrbitEnv`.

6. **`advanced_eval` re-simulates from scratch per horizon** — `quiet_curves_all`
   (`src/eval.rs:458–494`) clones the env once *per horizon* [3, 8, 21, 55] and re-steps
   from zero: 87 steps where 55 would do with one clone and snapshots at 3/8/21. Each
   cloned step also allocates a `refs: Vec<&[f64]>` (`eval.rs:475`). `resolve_fleets`
   (`eval.rs:294`) is O(H×F×P) swept checks with no broad phase. `advanced_eval` (per
   player) redoes work `advanced_eval_all` shares.

7. **`penguin` hot spots** — `incoming_by_planet` rebuilds a `HashMap<usize, Vec<Incoming>>`
   every act (`penguin.rs:114`); `melis_evaluate` (`penguin.rs:1121–1231`) clones two
   HashMaps per candidate and runs a 20-turn × O(P²) simulation per candidate (≤30
   candidates/step).

8. **`producer` hot spots** — `estimate_existing_arrivals` (`producer.rs:290`) is O(F×h×P)
   swept checks per act; `intercept_angle` (`producer.rs:878`) is O(eta_cap × P) per
   source-target candidate; `build_garrison_status` clones the arrivals matrix
   (`producer.rs:389`). None of it reuses the fleet→planet ETA memo
   (`build_fleet_planet_eta`) or `planet_aabb` that the pre-step caches already computed
   and *pass into* `act()` via `caches`.

9. **MCTS clones-per-decision** — `mcts.rs` clones the full env per candidate and per
   rollout (up to ~num_candidates × num_rollouts clones), each followed by fresh cache
   builds and `advanced_eval` (3.3 ms each).

10. **Per-step output buffer churn** — every `step_compile*` allocates + zeroes fresh
    output Vecs (`lib.rs:960–968` and V3 equivalents). At 1024 envs the V3 obs buffer alone
    is 30 MB/step (7393 f32 × 1024); zeroing it is a few ms per batch (~8%). Buffers are
    fully overwritten for written seats — they can live on the struct and skip the zeroing
    for those regions.

---

## 3. The 400% plan

Estimated per-change gains on the **V3 training rollout path with rule opponents**
(today ≈ 190–375 µs wall/env-step). Gains compound; conservative estimates.

| # | Change | What | Est. step-cost reduction |
|---|---|---|---|
| P0-1 | **Reuse post-step caches as next pre-step caches** — ✅ **LANDED 2026-06-12** | Per-env `StepCacheMemo` + `EnvStamp` fingerprint on `VectorizedOrbitWarsV3`; all 9 V3 step paths take/store it; invalidated on resets/state loads. Measured (interleaved A/B, 2 rounds): **+27%** on live seated, **+33%** on fleet-dense rule games, bitwise-identical trajectories. V1 variant tried and reverted (cheap caches + allocator churn → −17%); a `compute_into` buffer-reuse design would recover it. See OPTIMIZING.md changelog. | measured **×1.27–1.33** on V3 live states |
| P0-2 | **Expansion/feature mask = only seats that need it** | Pre-caches: expansions only for seats whose obs/masks are written or whose rule agent reads them; post-caches: learner seat only when `return_opp_obs=False`. Wire `compute_v3_step_caches_for_player`/`no_expansions` into the train paths. | −30–60 µs |
| P0-3 | **`target-cpu=native` (or `x86-64-v3`) release builds** for training boxes; add a `maturin` profile. | measured +15% on V3 | ×1.15 |
| P1-4 | **Hoist orbital invariants out of horizon tables** — ✅ **PARTIAL, LANDED 2026-06-13** | `PlanetMotion` precompute (`planet_motion`/`motion_pos`) hoists per-planet `atan2`/`sqrt`/comet-search out of the `T×P` position-table loops in `compute_step_caches`, `producer::build_positions`, `eval::positions`. Kept the exact `cos(base_angle+ω·t)` per sample (NO rotation recurrence) to stay bitwise-exact — verified by `debug_motion_parity`=0 over fractional `t` + full trajectory parity. Measured: **~−6% on `cache_base`**, end-to-end within noise at mid fleet density. Smaller than projected because the inbound *sweep* (not the table build) dominates `cache_base` once fleets are dense. See OPTIMIZING.md. **Not done**: rotation-recurrence variant (breaks bitwise parity — skipped on the correctness bar); cross-consumer table *sharing* (memory tradeoff); penguin's `melis` collision loop. The big remaining cache cost is the inbound sweep → folded into P1-5. | measured **~−6% cache_base**; reusable infra for P1-5 |
| P1-5 | **Physics broad phase + scratch buffers** | Reuse the planet AABB bitmask broad phase in `step()`'s fleet-collision loop; id→idx LUT for planet ids; stop cloning `Fleet` into `combat_lists` (store indices); persistent scratch (`removed`, `new_positions`, `combat_lists`, `alive` as `[bool;4]`). | −3 µs quiet, **×2–3 in fleet-dense states** (the 3.7k fps case) |
| P1-6 | **Rule-agent internals** | `producer`: replace `estimate_existing_arrivals` with the cached fleet→planet ETA memo; reuse intercept solutions across candidates. `penguin`: flat arrays instead of HashMap clones in `melis_evaluate`; build `incoming_by_planet` from `caches.inbound`/ETA memo. | producer 82→~25 µs, penguin 35→~15 µs |
| P2-7 | **`advanced_eval` restructure** | One clone stepping to max horizon with snapshots at [3,8,21]; broad-phase `resolve_fleets`; always use the `_all` sharing; hoist the `refs` Vec. | 3.3 ms → ~1.0–1.3 ms (**×2.5–3** on MCTS/eval paths) |
| P2-8 | **MCTS clone/eval budget** | Pool env clones (clone-from via `clone_from` to reuse allocations); evaluate candidates against a shared post-state cache; optionally truncate `no_op_horizons` for lookahead. | another ×1.5–2 on inference lookahead |
| P2-9 | **Output buffer pooling** | Keep obs/reward/mask buffers on the vec-env struct, hand NumPy copies only at the boundary (or write into caller-provided arrays); skip zeroing of fully-overwritten regions. | −10–30 µs/env at ≥1024 envs |

### Compounded effect

- **Training rollout (V3 + penguin/producer opponents)**: 190–213 µs → ~45–55 µs/env-step
  (P0-1 ×1.7 · P0-2 ×1.15 · P0-3 ×1.15 · P1-4/P1-6 ×1.5 · P1-5 ×1.1) ≈ **×4.0–4.6** ✅
- **Fleet-dense games (`greedy_expand`-like)**: 267 µs → ~55 µs ≈ **×4.5–5** (P1-5 dominates) ✅
- **Eval/MCTS/inference (win-value generation, arena lookahead)**: ×2.5–3 from P2-7 alone,
  ×4–6 with P2-8 + P0-3 ✅
- **V1 path** (already lean at 8.4 µs): P0-1 + P1-5 still apply (it also builds caches 2×,
  `lib.rs:1250/1272`) → est. ×1.5–2; it is no longer the constraint.

Order of attack: P0-1 → P0-2 → P1-4 → P1-6 → P1-5 → P2-7/8. P0-1 alone nearly doubles
training throughput and is parity-safe (same state ⇒ same caches); guard it with the
existing parity tests (`tests/test_dynamics.py`, `debug_v3_threat_cache_parity`).

### Correctness guardrails

Every change above is exact-math-preserving except the rotation recurrence (P1-4), which
replaces `atan2/sin/cos` per sample with an algebraically identical recurrence — float
drift is bounded over a 120-step horizon but must be validated against
`tests/test_dynamics.py` and the obs-parity fixtures before landing (or seeded from the
exact value every N samples). Cache reuse (P0-1) must be invalidated on `reset_indices`,
`debug_set_state`, seat resampling, and any debug mutation entry point.

---

## 4. Repro commands

```bash
maturin build --release -o /tmp/wheels && pip install /tmp/wheels/*.whl --force-reinstall --no-deps
cd python_version
python bench_wrapper.py raw          --num-envs 128 --n-steps 256 --num-agents 2
python bench_wrapper.py step_compile_train --num-envs 128 --n-steps 256 --num-agents 2
python bench_v3_env.py direct_noop     --num-envs 128 --steps 256 --players 2
python bench_v3_env.py components_live --num-envs 128 --steps 128 --players 2
python bench_v3_env.py rule          --rule penguin  --num-envs 128 --steps 256 --players 2
python bench_v3_env.py rule          --rule producer --num-envs 128 --steps 256 --players 2
python bench_v3_env.py rule_isolated --rule penguin  --num-envs 16  --steps 64  --players 2
```

`debug_advanced_eval` timing: step a `VectorizedOrbitWarsV3` ~120 steps with a rule
opponent, then time `env.debug_advanced_eval(idx, 0)` / `debug_advanced_eval_all(idx)`.
