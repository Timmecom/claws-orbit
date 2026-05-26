# Checklist 2 - Optimal Hot-Path Migration

Status: `[ ]` todo | `[~]` in progress | `[x]` complete | `[!]` blocked/rejected

---

## Step 0 - Setup

- [x] **0.1** Create this checklist from `PLAN-2.md` and mirror the existing checklist style - created with the same status/remark pattern
- [x] **0.2** Inspect current Python/Rust implementation points - located Python wrapper hot paths, `OpponentPoolV3`, Rust pool internals, and multi-rule endpoint allocation site

---

## Step 1 - Python-Side Fixes

- [x] **1.1** Fix learner-seat candidate generation so `random_0_1` no longer mutates all Rust seats every step - `_sample_learner_seats()` now returns NumPy candidates; reset still uses all-true Rust resample
- [x] **1.2** Resample Rust learner seats only for done envs after each step branch returns `dones` - added `_finish_step_seats(dones)` and wired step branches
- [x] **1.3** Cache opponent/path capability flags in `OrbitEnvV3.__init__()` - cached v2/opp/rule/pool flags and rule-agent name
- [x] **1.4** Replace per-step `getattr()`, `isinstance()`, and v2-needs checks with cached flags - stable path flags and rule names are cached; only per-call pool outputs remain dynamic
- [x] **1.5** Skip `_update_opponent_seats()` on modern paths and keep it only for `_nn_buf` fallback - modern returns no longer update fallback seat cache
- [x] **1.6** Reduce `_build_infos()` allocations and prefer step-return metrics when available - no-done minimal path returns the cached empty-info list copy and full path checks step-return episode metrics first
- [x] **1.7** Run Python-side verification tests - `py_compile`, definition-of-done, seat, pool, and episode-metric tests passed

---

## Step 2 - Rust Pool Caching

- [x] **2.1** Remove `cumulative_weights.clone()` from Rust pool resampling - resampling now uses a local RNG counter and immutable cumulative-weight borrow
- [x] **2.2** Add cached rule-name indices to `RustOpponentPool` and rebuild on resample - added `cached_rule_indices` and rebuild after all/done resampling
- [x] **2.3** Return cached rule-name indices from PyO3 instead of recomputing - `get_pool_rule_name_indices()` now copies the cache
- [x] **2.4** Build and run pool/seat verification tests - `maturin develop --release`, `test_rust_pool.py`, and `test_rust_seats.py` passed

---

## Step 3 - Cached Rust Rule Agents

- [x] **3.1** Add cached rule-agent fields to `VectorizedOrbitWarsV3` - added cached names and boxed agents to the Rust env state
- [x] **3.2** Extend `configure_opponent_pool()` to accept and cache rule names/agents - optional `rule_names` argument prebuilds rule agents
- [x] **3.3** Use cached rule agents in the multi-rule step endpoint - endpoint uses cached agents when configured, with compatibility fallback
- [x] **3.4** Update Python pool configuration to pass Rust rule names - `OpponentPoolV3.configure_rust_pool()` passes `self.rust_rule_names`
- [x] **3.5** Build and run multi-rule verification - covered by definition-of-done mixed rule checks and release build

---

## Step 4 - Merge Pool FFI Calls

- [x] **4.1** Add Rust `get_pool_assignments_and_rule_indices()` combined method - method returns assignments and cached rule indices in one dict
- [x] **4.2** Update `OpponentPoolV3.__call__()` to use the combined method - pool dispatch now uses one Rust call per step
- [x] **4.3** Run pool verification after FFI merge - Rust pool test passed using combined assignment/rule-index call

---

## Step 5 - Step-Return Episode Metrics

- [x] **5.1** Add Rust helper to finalize step dictionaries with `done_indices` and `episode_metrics` - added shared `finalize_step_dict()`
- [x] **5.2** Call the helper from all relevant step endpoints - wired V3 seated/random/noop/rule/split/mixed/multi step returns
- [x] **5.3** Update `_build_infos()` to consume step-return metrics before fallback FFI - Python now checks `done_indices`/`episode_metrics` first and falls back to `process_step_metrics()`
- [x] **5.4** Build and run episode-metrics verification - release build and episode metric tests passed

---

## Definition of Done

- [x] `python tests/test_definition_of_done.py` passes - all criteria passed
- [x] `python tests/test_rust_pool.py` passes - pool config/resample/distribution passed
- [x] `python tests/test_rust_seats.py` passes - fixed/random/partial wrapper seats passed
- [x] `python tests/test_episode_metrics.py` passes - process/minimal/full info paths passed
- [x] Short training smoke run completes or any blocker is documented - 1,000-step final-generation smoke completed and saved `.tmp\codex_plan2_checkpoints\codex_smoke_plan2c__31.zip`
