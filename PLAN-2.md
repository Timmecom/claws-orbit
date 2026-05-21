# Optimal Hot-Path Migration Plan

## Context
All 8 priorities of the Rust hot-path migration were implemented using "simplest approach" shortcuts. This plan addresses 9 identified performance bottlenecks to maximize rollout speed. A critical correctness bug (seat resampling every step) is included.

---

## GROUP 1 — Python-side fixes (no Rust rebuild)
**Files**: `python_version/orbit_env_v3.py`

### Fix 1 — CRITICAL BUG: `_sample_learner_seats()` resamples ALL envs every step
**Impact**: HIGH (correctness + perf)  
**Location**: `orbit_env_v3.py:298-306`

`_sample_learner_seats()` passes `np.ones(num_envs, dtype=bool)` to `resample_done_seats()` every step — all envs get new random seats every step instead of only done envs.

**Fix**: The method is called BEFORE the step (line 338), so we don't know dones yet. The Rust step endpoints only apply `reset_learner_indices` for done envs, so pre-generating candidate seats for all envs is fine. The bug is that `resample_done_seats()` also mutates `self.learner_indices` inside the Rust struct.

1. Change `_sample_learner_seats()` for `random_0_1` mode to use `np.random.randint(0, 2, size=(num_envs,))` (no Rust FFI call) — just generate candidates
2. After each step branch returns `dones`, call `self.env.resample_done_seats(dones)` to update Rust internal state for only done envs
3. In `reset()`, keep calling `resample_done_seats(all_true)` since all envs really are resetting

### Fix 5 — Cache per-step Python overhead
**Impact**: MEDIUM  
**Location**: `orbit_env_v3.py:290-296, 340-344, 415-422`

Every step does: 4x `getattr()`, 2x `isinstance()`, `_needs_v2_opp_obs()` iterating opponent list, `np.asarray()` + `.any()` checks.

**Fix**: Add cached flags in `__init__()` after opponent_fn is set:
- `self._cached_needs_opp_obs = self._needs_opp_obs()`
- `self._cached_needs_v2 = self._needs_v2_opp_obs()`
- `self._cached_is_rust_rule` + `self._cached_rule_agent_name`
- `self._cached_uses_rust_rule_pool`, `self._cached_uses_v2_obs_pool`

Replace all per-step `isinstance()`, `getattr()`, `_needs_v2_opp_obs()` calls with cached flags.

### Fix 7 — Skip `_update_opponent_seats()` on modern paths
**Impact**: LOW  
**Location**: `orbit_env_v3.py:308-311, 447-448, 471-472`

`_update_opponent_seats()` is called after every done-env step, but `_opponent_abs_seats` is only used in the fallback `_nn_buf` path (line 487). All modern paths (rule, multi-rule, split-actions) don't use it.

**Fix**: Only call `_update_opponent_seats()` in the `_nn_buf` fallback path (before line 487), not in rule/split-actions/multi-rule branches.

### Fix 9 — Reduce `_build_infos()` allocations
**Impact**: LOW-MEDIUM  
**Location**: `orbit_env_v3.py:518-565`

Every step allocates `[{} for _ in range(num_envs)]` even when no envs are done (common case).

**Fix**:
- Pre-allocate `self._empty_infos = [{} for _ in range(num_envs)]` in `__init__`
- On no-done steps (minimal mode), return `list(self._empty_infos)` (shallow copy — SB4 VecMonitor may mutate)
- Use direct `result["key"]` with try/except instead of `hasattr(result, "get")` + `result.get()`

---

## GROUP 2 — Rust-side caching (requires `maturin develop --release`)
**Files**: `src/lib.rs`

### Fix 6 — Eliminate `cumulative_weights.clone()` in sampling
**Impact**: MEDIUM  
**Location**: `lib.rs:2098-2117` (`resample_all`, `resample_done`)

Borrow checker workaround: `cumulative_weights` cloned every call to avoid double mutable borrow.

**Fix**: Copy `rng_counter` to a local before the loop, borrow `cumulative_weights` immutably:
```rust
fn resample_all(&mut self) {
    let n = self.entries.len();
    let mut rng = self.rng_counter;
    for slot in self.assignments.iter_mut() {
        *slot = Self::sample_one(&mut rng, &self.cumulative_weights, n);
    }
    self.rng_counter = rng;
}
```
Same pattern for `resample_done`. No clone needed.

### Fix 8 — Cache `build_rule_name_indices()` result
**Impact**: MEDIUM  
**Location**: `lib.rs:2119-2140`

Allocates `Vec<i32>` of size `N*(P-1)` every call from Python.

**Fix**:
1. Add `cached_rule_indices: Vec<i32>` field to `RustOpponentPool`
2. Rebuild cache in `resample_all()` and `resample_done()` after updating assignments
3. `get_pool_rule_name_indices()` PyO3 method copies from cache instead of recomputing

### Fix 3 — Cache rule agents in `VectorizedOrbitWarsV3`
**Impact**: HIGH  
**Location**: `lib.rs:4150-4153` (multi-rule endpoint rebuilds `Vec<Box<dyn RuleAgent>>` from strings every call)

**Fix**:
1. Add `cached_rule_agents: Vec<Box<dyn RuleAgent>>` + `cached_rule_agent_names: Vec<String>` to `VectorizedOrbitWarsV3`
2. Modify `configure_opponent_pool()` to also accept `rule_names: Vec<String>`, pre-build agents:
   ```rust
   self.cached_rule_agents = rule_names.iter().map(|n| get_rule_agent(n)).collect();
   self.cached_rule_agent_names = rule_names;
   ```
3. In multi-rule endpoint, use `&self.cached_rule_agents` instead of rebuilding
4. Update Python `configure_rust_pool()` to pass `self.rust_rule_names` as second arg

---

## GROUP 3 — Merge FFI calls
**Files**: `src/lib.rs`, `python_version/orbit_env_v3.py`, `python_version/train_v3.py`

### Fix 2 — Merge pool assignments + rule indices into one FFI call
**Impact**: MEDIUM-HIGH  
**Location**: `train_v3.py:711-713` (2 FFI calls per step), `lib.rs` PyO3 methods

**Fix**:
1. Add `get_pool_assignments_and_rule_indices()` Rust method returning a dict with both arrays
2. Uses cached `rule_indices` from Fix 8 — just two memcpy-to-numpy in one boundary crossing
3. Update `OpponentPoolV3.__call__()` to use single combined call

### Fix 4 — Integrate episode metrics into step return dict
**Impact**: MEDIUM  
**Location**: `lib.rs` (all step endpoints), `orbit_env_v3.py:538-564`

**Fix**:
1. Add a shared helper method in `impl VectorizedOrbitWarsV3`:
   ```rust
   fn finalize_step_dict(&mut self, py: Python, dict: &PyDict,
       metrics_out: &[u32], done_out: &[bool]) -> PyResult<()>
   ```
   This calls `accumulate_and_collect_episode_metrics()` and adds `done_indices` + `episode_metrics` keys to the dict.
2. Call `finalize_step_dict()` at the end of each step endpoint, after `py.allow_threads`
3. Update `_build_infos()` to check for `done_indices` key in result first; skip `process_step_metrics()` FFI call if present
4. Keep `process_step_metrics()` for backward compat

---

## Implementation Order

| Step | Fixes | Effort | Why this order |
|------|-------|--------|----------------|
| 1 | #1 (bug), #5, #7, #9 | Low | Python-only, no rebuild. Fixes critical bug first. |
| 2 | #6, #8 | Medium | Rust pool internals, isolated changes. |
| 3 | #3 | Medium | Depends on pool being configured (touches configure_opponent_pool signature). |
| 4 | #2 | Low | Depends on #8 (cached indices). |
| 5 | #4 | Medium | Touches all step endpoints, highest risk. |

---

## Verification

After each group:
1. `maturin develop --release` (Groups 2-3)
2. `python tests/test_definition_of_done.py` — all 9 tests pass
3. `python tests/test_rust_pool.py` — pool config, resample, weight distribution
4. `python tests/test_rust_seats.py` — fixed_0, random_0_1, partial resample
5. `python tests/test_episode_metrics.py` — process_step_metrics, minimal/full infos

After all groups:
6. Short training run (`python python_version/train_v3.py` for ~1000 steps) — verify no errors, reward curves normal, step throughput improved