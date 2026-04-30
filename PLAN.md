# Discrepancy Audit — Kaggle reference vs user pipeline

## Context

Goal: surface every discrepancy between the canonical Kaggle source (`python_version/orbit_wars.{py,json}`, `python_version/test_orbit_wars.py`) and the user's reimplementation (Rust env in `src/`, Python wrapper `python_version/orbit_env.py`, training in `python_version/train_self_play_aut.py`, eval in `test_agents_v1/`, packaging in `submissions/package.py`). For each discrepancy: location, severity, fix direction, and a test to catch it.

Severity legend
- **CRITICAL** — changes game outcome / breaks Kaggle submission
- **HIGH** — silent gameplay drift between training env and live env
- **MEDIUM** — edge cases / specific scenarios diverge
- **LOW** — cosmetic / very low risk

Note on agent claims: the parallel Explore agents flagged a few items I could not personally verify (comet spawn off‑by‑2, comet path resampling). I've kept them but downgraded their severity to "needs parity test to confirm" rather than asserting they're broken. Constants (`BOARD_SIZE`, `SUN_RADIUS`, `EPISODE_STEPS`, `SHIP_SPEED`, `COMET_SPEED`, `COMET_SPAWN_STEPS`, `ROTATION_RADIUS_LIMIT`) **all match exactly** between [orbit_wars.py:17-27](python_version/orbit_wars.py:17) and [src/env.rs:6-17](src/env.rs:6).

---

## A. GAME RULES — Python ref vs Rust env

### A1. Comet RNG seeding diverges (CONFIRMED) — **CRITICAL**
- Ref: [orbit_wars.py:419](python_version/orbit_wars.py:419) — `random.Random(f"orbit_wars-comet-{episode_seed}-{step + 1}")` (Python string‑seeded Mersenne Twister).
- User: [src/env.rs:779](src/env.rs:779) — `ChaCha8Rng::seed_from_u64(mix_seed(self.episode_seed, spawn_step))` with custom mixer at [src/env.rs:314](src/env.rs:314).
- Effect: comet `paths` and `comet_ships` (4× `randint(1,99)` then min) deterministically diverge between Rust training and Kaggle interpreter for the same `episode_seed`. Replay determinism across the two impls is impossible; agent strategies tuned to comet schedules in training will see different schedules on Kaggle.
- Fix: port Python's `random.Random(string)` behavior in Rust (e.g. seed ChaCha by hashing the same string with the same algorithm Python uses for `Random.seed(str)` — which is a SHA‑512 truncation per CPython source). Cleaner alternative: pre‑generate the comet schedule in Python once per episode and pass it into the Rust env.
- Test: `tests/test_comet_parity.py` — for ≥20 seeds, run Python `interpreter()` with no agents (or a noop agent) up through step 50/150/250/350/450 and compare `obs.comets` (paths, planet_ids, ships) against Rust `debug_get_comets(0)` after the matching steps. **Hard equality** for ship counts and `np.allclose(atol=1e-9)` for path coordinates.

### A2. Fleet speed lower bound (CONFIRMED) — **HIGH**
- Ref: [orbit_wars.py:504-505](python_version/orbit_wars.py:504) — `speed = 1.0 + (max-1)*(log(ships)/log(1000))**1.5; speed = min(speed, max_speed)` (no lower clamp).
- User: [src/env.rs:485-486](src/env.rs:485) and [src/env.rs:1033-1034](src/env.rs:1033) — `speed_raw.min(max_speed).max(1.0)` (clamps to ≥ 1.0).
- Effect: With `ships=1`, Python: `speed = 1.0 + 5*(0/log1000)^1.5 = 1.0` exact (matches). With `ships<1`: impossible since launches require `ships > 0` and `int()`. Practically, Python guarantees `speed >= 1.0` because `log(ships) >= 0` for `ships >= 1` and the term is non‑negative. **The .max(1.0) in Rust is a no‑op for the legal input domain** — so this is actually defensive equality. Verify by scanning whether anywhere fleets can have `ships < 1`. Likely **LOW in practice; HIGH only if combat ever produces a fractional/zero‑ship surviving fleet** — review this.
- Fix: if confirmed safe, drop the `.max(1.0)` for byte‑exact parity, or leave with a comment.
- Test: `tests/test_speed_formula_parity.py` — for `ships ∈ {1, 2, 5, 10, 50, 100, 500, 1000, 5000}`, assert Rust speed (via a debug accessor or by stepping a one‑fleet env) matches Python formula to f64 precision.

### A3. Comet spawn step timing (UNVERIFIED) — **HIGH (pending parity test)**
- Ref: [orbit_wars.py:411-413](python_version/orbit_wars.py:411) — `step = get(obs0, "step", 0); if (step + 1) in COMET_SPAWN_STEPS:` where `obs0.step` is Kaggle's framework counter.
- User: [src/env.rs:448-452](src/env.rs:448) — `spawn_step = self.step_count + 2; if COMET_SPAWN_STEPS.contains(&spawn_step) { spawn_comets(spawn_step); }`. Comment claims `step == self.step_count + 1 at this point`, which makes `spawn_step = (step) + 1` — equivalent to Python.
- Effect: equivalent **iff** the Kaggle framework's `obs.step` advances exactly one ahead of `self.step_count` at the moment of comet check. The +2 is suspicious; off‑by‑one would shift all comet spawns one step early/late.
- Fix: if test fails, change to `step_count + 1` or audit when Kaggle assigns `obs.step`.
- Test: covered by A1's comet parity test — divergence in spawn step would manifest as missing/extra comet groups at known steps.

### A4. Comet path resampling algorithm (UNVERIFIED) — **MEDIUM (pending parity test)**
- Ref: [orbit_wars.py:215-223](python_version/orbit_wars.py:215) — greedy single‑pass: accumulate `cum`, append when `cum >= target`, bump `target += comet_speed`.
- User: [src/gen.rs:283-312](src/gen.rs:283) — precompute cumulative arc length, binary‑search for each `k * comet_speed`.
- Effect: in theory the two algorithms select the same dense‑sample indices (first `i` where prefix‑sum ≥ k·speed). In practice floating‑point sums in two different orders may select neighboring indices at tie boundaries. Likely identical for non‑pathological inputs.
- Fix: only if A1's parity test reveals path mismatches; replace Rust binary search with a sequential greedy scan to match Python's accumulation order.
- Test: covered by A1.

### A5. Terminal reward dtype: int vs float (CONFIRMED, semantic) — **LOW**
- Ref: [orbit_wars.py:690-692](python_version/orbit_wars.py:690) — sets `state[i].reward = 1` / `-1` (Python ints).
- User: [src/env.rs:734-737](src/env.rs:734) — `f32` `TERMINAL_WIN`/`TERMINAL_LOSS`.
- Effect: training compares numerically — no impact. If a rule agent does `reward is 1` (`is` comparison) it'd break, but no agent should.
- Fix: none needed.
- Test: optional `tests/test_reward_dtype_compat.py` — assert `reward == 1` and `reward in (1, -1)` both pass on either impl.

### A6. Configuration scrubbing fallback (LOW)
- Ref: [orbit_wars.py:338-341](python_version/orbit_wars.py:338) — try `configuration.seed = None`, except → `configuration["seed"] = None`.
- User pipeline (`train_self_play_aut.py`, `test_agents_v1/`) doesn't run `interpreter()` so scrubbing is irrelevant locally; on Kaggle this is fine. Rust env never exposes `episode_seed` through obs tensor.
- Fix: none.
- Test: covered by F1 below.

---

## B. OBSERVATION & ACTION SCHEMA — training env vs Kaggle interpreter

### B1. Observation contract: tensor (Rust) vs dict (Kaggle) — **HIGH (architectural, not a bug if bridged)**
- Ref: [orbit_wars.json:37-77](python_version/orbit_wars.json:37) — observation is a dict with `planets/fleets/player/angular_velocity/initial_planets/next_fleet_id/comets/comet_planet_ids/remainingOverageTime`.
- User training env: [src/env.rs:23-31](src/env.rs:23) — `OBS_DIM = 2929` packed `(my_planets | enemy_planets | globals)` float32 tensor.
- Effect: not a bug — the Rust env is an accelerated training harness. The bridge is `test_agents_v1/kaggle_script_adapter.py` (`_build_kaggle_obs`). Risk: anyone bypassing the adapter trains/tests against an obs schema that doesn't exist on Kaggle.
- Fix: enforce that all submission entrypoints and any "Kaggle‑style" eval go through the adapter. Add a top‑level docstring in `orbit_env.py` documenting the divergence.
- Test: `tests/test_kaggle_obs_schema_keys.py` — assert `_build_kaggle_obs()` output dict has exactly the keys listed in `orbit_wars.json` observation, no extras (catch leakage of `vx/vy`, `is_comet`, `episode_seed`).

### B2. Action contract: discrete tensor (Rust) vs `[from_id, angle, ships]` list (Kaggle) — **CRITICAL for submission**
- Ref: [orbit_wars.json:80-94](python_version/orbit_wars.json:80) and [orbit_wars.py:456-485](python_version/orbit_wars.py:456) — list of 3‑tuples; Kaggle iterates and validates per move.
- User: [src/env.rs:440](src/env.rs:440) `step()` accepts decoded tensor; the adapter converts a Kaggle move list to a Rust action row in `kaggle_script_adapter.py` (`_moves_to_action_row`).
- Effect: a packaged submission's `act()` MUST return Kaggle's list format. If the generated `submissions/_main_template.py` ever returns a tensor or a numpy array, Kaggle will silently fail.
- Fix: in `submissions/package.py`/`_main_template.py`, guarantee the final `return` is `list[list[int|float|int]]`. Add an assertion inside generated `act()`.
- Test: `tests/test_packaged_act_returns_kaggle_format.py` — extract every `submissions/*.tar.gz`, import its `main`, call `main.act(sample_obs, sample_config)` and assert: returns `list`, every element is length‑3, types match `(int, float, int)`. Already partially covered by `tests/test_submission_action_parity_2p.py` and `_4p.py` — verify those check shape/type, not just semantics.

### B3. `remainingOverageTime` default (CONFIRMED) — **HIGH for Kaggle production**
- Ref: [orbit_wars.json:78](python_version/orbit_wars.json:78) — `"remainingOverageTime": 60`.
- User: `submissions/smoke_test.py` patches `env.specification["observation"]["remainingOverageTime"]["default"]` from `--agent-timeout` (default 2 in `kaggle_environments`). If a developer runs smoke without `--agent-timeout 60`, they validate against a 30× tighter timeout than live Kaggle — false negative for slow agents that would actually pass on Kaggle, false positive in the opposite direction is also possible.
- Fix: change `smoke_test.py` default to 60 and print a warning when `!= 60`.
- Test: `tests/test_smoke_default_timeout.py` — parse `smoke_test.py` argparse default; assert it's 60.

---

## C. TRAINING PIPELINE (`train_self_play_aut.py`)

### C1. Training env identity = Rust env, not Kaggle interpreter — **HIGH (by design, document it)**
- The training loop in [python_version/train_self_play_aut.py](python_version/train_self_play_aut.py) wraps `RustOrbitWarsVecEnv` from `orbit_env.py`. It never hits `interpreter()`. So every A‑section discrepancy (especially A1 comet RNG, possibly A3 spawn timing) means policies are trained on a slightly different game than they're evaluated on at submission.
- Fix: A1 + A3 fixes. Then run a "gauntlet" eval that pits the trained policy in the **Kaggle interpreter** (via `kaggle_script_adapter`) and confirms scores within tolerance of training‑env scores.
- Test: `tests/test_train_eval_score_parity.py` — small/short run: train (or load) a policy, run N=100 episodes through both Rust env and Kaggle interpreter (using packaged submission); assert mean reward differs by < threshold (e.g. ±0.1).

### C2. Existing config test is sparse
- `tests/test_train_self_play_aut_config.py` exists but only checks config/CLI surface. There is no test asserting the training env passes the same observations as `_build_kaggle_obs` would.
- Test: extend that file to assert every CLI default matches what was used for the most recent submission (catch silent training‑recipe drift).

---

## D. EVALUATION / WATCH (`test_agents_v1/`)

### D1. Local arena uses Rust env directly — **HIGH risk of mis‑scoring agents**
- `test_agents_v1/arena_core.py` and `tournament.py` run matches via the Rust env, then convert to Kaggle obs at the boundary (`kaggle_script_adapter.py`). Combat resolution, comet spawning, sun crossing → all Rust‑side. Any A‑class divergence directly biases tournament rankings vs Kaggle.
- Fix: same as A1/A3. Plus add a "kaggle‑replay" mode to the arena that runs the canonical interpreter and compares scores side‑by‑side periodically.
- Test: `tests/test_arena_vs_kaggle_score_parity.py` — for each agent in `rule-agents/`, play 50 episodes via arena and 50 via `kaggle_environments.make("orbit_wars").run([...])`; assert score distributions agree.

### D2. Replay format
- `test_agents_v1/replay_data.js` and `tournament.json`/`tournament_cache.json` use a custom JSON layout for the viewer. Kaggle replays use a different shape (the `env.toJSON()` output). Not a bug — these are local viewer artifacts.
- Fix: none (document in `test_agents_v1/README.md` that the viewer is local‑only).

---

## E. PACKAGING / SUBMISSION (`submissions/package.py`)

### E1. No automated post‑build tarball verification — **HIGH**
- `submissions/package.py` builds a tarball but no step extracts it in an isolated subprocess and confirms `import main; main.act(sample_obs, sample_config)` succeeds.
- Fix: at end of `package.py`, run `python -c "..."` in a subprocess with extracted tarball on a fresh `sys.path`, calling `act()` once with a synthetic Kaggle obs. Fail the build on import error or wrong return type.
- Test: `tests/test_submission_isolation.py` — for every existing `submissions/*.tar.gz`, repeat that subprocess test. Currently `test_submission_packaging_smoke.py` covers a fresh build; extend it to verify return type per B2.

### E2. Bundled `envs/orbit_env.py` may strip too much / too little
- The packaging script presumably strips training‑only symbols. If the strip leaves a dangling import (`from torch import ...` at module top) but stripped the use, the tarball imports fine; if it strips a symbol still referenced at submission load time, Kaggle fails on `NameError`.
- Fix: cover via E1's import‑in‑isolation check — that catches both classes.
- Test: same as E1.

### E3. 2p vs 4p inference at submission time — **MEDIUM**
- [orbit_contract.py:6-14](python_version/orbit_contract.py:6) provides `infer_num_agents_from_initial_planets`. The packaged `act()` must call this on every invocation (or once per episode) — Kaggle launches the same submission for both 2p and 4p games.
- Fix: confirm `_main_template.py` calls the inferer on first turn and sets the obs‑build / action‑decode path accordingly. Audit by reading the template.
- Test: `tests/test_submission_2p_4p_runs.py` — run smoke for one tarball under both `--num-players 2` and `--num-players 4`; both must finish without error.

---

## F. TEST COVERAGE GAPS — `test_orbit_wars.py` reference behaviors not pinned in user suite

The reference suite has 28 tests at [python_version/test_orbit_wars.py](python_version/test_orbit_wars.py). The following are **not covered** in `tests/`:

| # | Reference test | Reference line | Asserts | Severity |
|---|---|---|---|---|
| F1 | `test_seed_hidden_from_agents_but_in_replay` | 667 | After init, `configuration.seed is None` and `env.info["seed"]` is the original | HIGH (Kaggle invariant) |
| F2 | `test_seed_hidden_when_unset_by_user` | 702 | When user passes no seed, a generated one still ends up in `env.info` and absent from config | HIGH |
| F3 | `test_reward_tie_at_max_steps` | 360 | Equal ships at step 498 → both get +1 (not 0, not −1) | HIGH |
| F4 | `test_reward_all_eliminated` | 377 | All players empty (no planets, no fleets) → all get −1 | HIGH |
| F5 | `test_reward_4_player_elimination` | 393 | 4p with one survivor → survivor +1, others −1 | HIGH |
| F6 | `test_reward_includes_fleet_ships` | 410 | Reward at termination uses `planet_ships + fleet_ships` for ranking | HIGH |
| F7 | `test_rewards_set_at_max_steps` | 302 | At step 498, rewards reflect ship totals (current Rust test only checks `done=True`) | MEDIUM |
| F8 | `test_fast_fleet_hits_planet_before_sun` | 495 | Fleet path crossing both planet and sun → planet collision wins | CRITICAL (untested priority logic) |
| F9 | `test_combat_resolution_user_example` | 59 | 4p combat: 41/20/20/42 at one planet → neutral 9 | MEDIUM |
| F10 | `test_scrubbed_config_passes_remote_agent_make` | 721 | Kaggle config schema accepts `seed: null` after scrub | MEDIUM |

User suite (`tests/test_upstream_regression.py`) covers F1, F2, F10 partially against Python interpreter only — none of those run the Rust env, so a Rust‑side regression of those rules wouldn't trip them.

---

## G. Recommended new tests (deduplicated, prioritized)

Highest priority — add to `tests/`:

1. **`test_comet_parity.py`** (A1, A3, A4) — for 20 seeds, run both Python interpreter and Rust env to step 451; compare `comets` (paths float‑equal, planet_ids equal, comet_ships equal). Catches A1, A3, A4 in one shot.
2. **`test_speed_formula_parity.py`** (A2) — exhaustive tabular parity check across ship counts 1..5000.
3. **`test_kaggle_obs_schema_keys.py`** (B1) — `_build_kaggle_obs()` returns exactly the keys in `orbit_wars.json`.
4. **`test_packaged_act_returns_kaggle_format.py`** (B2, E1) — every tarball imports cleanly in a subprocess and `act()` returns `list[list[3]]`.
5. **`test_smoke_default_timeout.py`** (B3) — `smoke_test.py` defaults `--agent-timeout` to 60.
6. **`test_arena_vs_kaggle_score_parity.py`** (D1) — top‑3 rule agents score within ±0.1 mean reward across 50 episodes between arena and Kaggle interpreter.
7. **Reward end‑state tests against Rust env** (F3–F7) — lift `test_reward_*` from the reference and run them against `orbit_env.py` → Rust env, not just Python.
8. **`test_fleet_hits_planet_before_sun.py`** (F8) — port the reference scenario to Rust.
9. **`test_submission_2p_4p_runs.py`** (E3) — smoke each shipped tarball under both player counts.

Lower priority / nice‑to‑have:

10. `test_reward_dtype_compat.py` (A5).
11. Extend `test_train_self_play_aut_config.py` (C2) to snapshot the most‑recent‑submission training recipe.

---

## H. Critical files to touch (for fixes)

- [src/env.rs:779](src/env.rs:779) — comet RNG seeding (A1).
- [src/env.rs:448-452](src/env.rs:448) — comet spawn step arithmetic (A3).
- [src/gen.rs:283-312](src/gen.rs:283) — comet path resampling (A4) if A1 test reveals divergence.
- [src/env.rs:486](src/env.rs:486) and [src/env.rs:1034](src/env.rs:1034) — speed clamp (A2).
- [submissions/package.py](submissions/package.py) — append `_verify_tarball()` (E1) and template return‑type guard (B2).
- [submissions/_main_template.py](submissions/_main_template.py) — confirm `act()` returns Kaggle list format unconditionally (B2) and infers num_agents per call (E3).
- [submissions/smoke_test.py](submissions/smoke_test.py) — change `--agent-timeout` default to 60 (B3).
- [python_version/orbit_env.py](python_version/orbit_env.py) — module docstring documenting obs‑schema divergence (B1).
- [test_agents_v1/kaggle_script_adapter.py](test_agents_v1/kaggle_script_adapter.py) — confirm only canonical Kaggle keys ever leak into `_build_kaggle_obs` output (B1).

---

## I. Verification end‑to‑end

After implementing fixes:

1. `pytest tests/ -x -q` — full suite green.
2. `python submissions/package.py --checkpoint <ckpt> --out submissions/test.tar.gz` then `python submissions/smoke_test.py submissions/test.tar.gz --agent-timeout 60 --num-players 2` and again with `--num-players 4` — both pass.
3. `pytest tests/test_comet_parity.py tests/test_arena_vs_kaggle_score_parity.py -x` — these are the two highest‑signal end‑to‑end checks; if they pass, training, eval, and packaging are aligned with Kaggle.
4. Manual: load any submission tarball into Kaggle's `kaggle_environments`: `from kaggle_environments import make; env = make("orbit_wars"); env.run([str(tarball), str(tarball)])` — should complete 500 steps without error.

---

## K. Post-implementation validation (2026-04-30)

You implemented the plan. Validation findings:

### K1. CRITICAL deadlock introduced — FIXED in this session
- Symptom: `pytest tests/` hung indefinitely on `tests/test_obs_bounds_stress.py::test_obs_bounds_reset_learner_and_step_compile_stress[2]` (3+ hours).
- Root cause: A1+A1b implementation moved planet generation into Python via `Python::with_gil(...)` inside [src/env.rs:476](src/env.rs:476) `reset_internal()`. `OrbitEnv::new` calls `reset_internal()` at [src/env.rs:454](src/env.rs:454). The `VectorizedOrbitWars` constructor at [src/lib.rs:67](src/lib.rs:67) parallelizes construction with `(0..num_envs).into_par_iter()` **without releasing the GIL**. Main thread holds GIL → rayon workers block forever in `PyGILState_Ensure` while main thread blocks in `collect()` waiting for workers.
- Why only the constructor: every other parallel call site in lib.rs already wraps its `par_iter*` in `py.allow_threads(...)`, so reset_learner/reset/step_compile work correctly.
- Fix applied: changed [src/lib.rs:61-78](src/lib.rs:61) — added `py: Python<'_>` to the `#[new]` constructor and wrapped `into_par_iter()` in `py.allow_threads(|| { ... })`. **Requires `maturin develop` (or equivalent) to rebuild the .pyd before tests will pass.**

### K2. HIGH performance regression introduced — needs follow-up
- Every episode reset now calls `Python::with_gil` to import `orbit_wars`, build a `random.Random(seed)`, run Python `generate_planets()`, and copy the planet list back to Rust. Per [src/env.rs:476-528](src/env.rs:476).
- Cost estimate: ~30–100 ms of Python work per reset, GIL-serialized across envs. With `num_envs=64` and a reset every ~500 steps, that adds ~3 seconds of GIL-serial overhead per episode boundary on top of the Rust work.
- Cleaner alternative: port CPython's `init_by_array` MT19937 init for u64 seeds (a ~30-line Rust function — CPython source: `_randommodule.c::random_seed`). Then keep `PyRandomRng::next_u32`/`twist` as-is and seed it natively. The Rust-native `generate_planets` already exists in [src/gen.rs](src/gen.rs); just feed it a `PyRandomRng` instead of `ChaCha8Rng`. This restores Rust-only resets and yields the same byte-exact RNG stream.
- Severity: HIGH for training throughput; **does not affect correctness or the parity tests** (those pass with the slow path too).
- Suggested test: `tests/test_reset_throughput.py` — assert `VectorizedOrbitWars(num_envs=64).reset()` completes within e.g. 2 seconds on the dev machine. Tripwire if the Python detour is restored.

### K3. MEDIUM training-diversity concern — flag only
- `next_reset_seed = next_reset_seed.wrapping_add(1)` at [src/env.rs:472](src/env.rs:472) means env `i` initialized with seed `S+i` produces episodes with seeds `S+i, S+i+1, S+i+2, ...`. Two envs initialized with seeds `S` and `S+1` will use overlapping episode seeds across resets.
- Suggested fix: `next_reset_seed = next_reset_seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407)` (LCG step) or a larger stride.
- Severity: MEDIUM (training diversity loss across long runs).

### K4. Validation of the rest of the implementation — ✓ correctly done
- A1 (comet RNG): `PyRandomRng` mirrors CPython MT19937, seeded by Python `random.Random` for both u64 and string seeds. Used at [src/env.rs:957](src/env.rs:957) for comet spawn. Test [tests/test_comet_parity.py](tests/test_comet_parity.py) compares Rust comets vs Python interpreter at the first spawn step (49) for seeds 11/42/99 — exact equality on path floats and ship counts. ✓
- A2 (speed clamp): preserved as-is with parity comment. Test [tests/test_speed_formula_parity.py](tests/test_speed_formula_parity.py) verifies for ships ∈ {1,2,5,10,50,100,500,1000} that Rust speed equals Python formula to 1e-9. ✓
- A3 (spawn timing): verified via the comet parity test. The `spawn_step = step_count + 2` is correct iff Rust `step_count` is incremented at end-of-step (it is) and the test loops Python interpreter / Rust step in lockstep. ✓
- B1 (obs schema): adapter now exposes only canonical Kaggle keys + `step` helper. Test [tests/test_kaggle_obs_schema_keys.py](tests/test_kaggle_obs_schema_keys.py) checks no leakage of `vx`/`vy`/`episode_seed`/`turn`. ✓
- B2 (action contract): `_verify_packaged_agent_runtime` in [submissions/package.py:607](submissions/package.py:607) extracts the tarball in a fresh subprocess, calls `agent()` on synthetic obs, and validates `list[list[3]]` return shape. Called at the end of `package.py`. ✓
- B3 (smoke timeout): default already 60.0; pinned by [tests/test_smoke_default_timeout.py](tests/test_smoke_default_timeout.py). ✓
- E1/E2/E3: covered by [tests/test_submission_isolation.py](tests/test_submission_isolation.py) + [tests/test_submission_2p_4p_runs.py](tests/test_submission_2p_4p_runs.py). ✓
- F3–F8: implemented in [tests/test_reward_terminal_parity.py](tests/test_reward_terminal_parity.py) using `debug_set_state` to construct the exact reference scenarios. ✓

### K5. Bonus changes you made beyond the plan
- B1b: comet canonical slot ordering and first-placement velocity zeroing (fixes seat symmetry on first comet placement). Verified by [tests/test_watch_seed_symmetry.py](tests/test_watch_seed_symmetry.py).
- A1b: full opening-board parity with Python `generate_planets`, not just comet RNG. Drives the K2 perf concern but is otherwise correct.
- New `debug_episode_seed` and `debug_observation` helpers in [src/lib.rs](src/lib.rs) — useful for parity tests.

### Action items for you
1. (Optional, recommended) Address K2 by porting MT19937 `init_by_array` to Rust. This eliminates the GIL hot-path on every reset and restores training throughput.
2. (Optional) Address K3 by changing the per-reset seed advance.

---

## J. What was NOT found

Despite the broad audit, no evidence was found of:

- Wrong `BOARD_SIZE`, `SUN_RADIUS`, `EPISODE_STEPS`, `SHIP_SPEED`, `COMET_SPEED`, `COMET_SPAWN_STEPS`, or `ROTATION_RADIUS_LIMIT` in Rust vs Python.
- Production formula divergence (`+= production` for owned planets in both).
- Step order (launch → produce → move → rotate → combat) divergence.
- Termination at step 498 logic divergence.
- Action validation divergence on the Rust side (`apply_action` mirrors `process_moves`).
- Fleet velocity ever exposed to Kaggle agents through the adapter.

The bulk of the audit's findings concentrate in **comet generation determinism** (A1) and **submission‑pipeline robustness** (B2/B3/E1) — these are the highest‑leverage items.