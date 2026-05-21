# PLAN.md — Move Remaining Python Hot-Path Work into Rust for Faster Training

## Purpose

This plan describes how to remove the remaining Python-side per-step overhead from the Orbit Wars V3 training path by moving or minimizing work around opponent dispatch, action assembly, action masking, episode metadata, and seat management.

The goal is not to rewrite the training stack. The goal is to preserve the current SB4/PPO training behavior while making the rollout path cheaper, especially at high `num_envs` and in 4-player self-play phases.

## Current performance picture

The important baseline is that the core env is already mostly Rust-side:

- V3 env stepping, V3 observation writing, V3 action compilation, reward shaping, auto reset, terminal observations, and learner metrics are already handled by `VectorizedOrbitWarsV3` in `src/lib.rs`.
- Python still orchestrates opponent selection, opponent action generation for checkpoint/Python opponents, action tensor assembly, learner-seat arrays, info dicts, and PyTorch action masking.
- Direct Rust fast paths already exist for `rust_random`, `direct_noop`, and `rust_rule:*` opponents.

Expected combined improvement after implementing the highest-value fixes:

| Scenario | Rollout-speed estimate | Full training wall-clock estimate |
|---|---:|---:|
| Current V3 self-play with mostly V3 checkpoint opponents | `1.15x–1.35x` | `1.09x–1.21x` |
| Rule-heavy phases with Python/V2 rule opponents currently active | `1.5x–2.5x` | depends on PPO update cost |
| Already-direct Rust-rule/random/noop phases | `1.05x–1.15x` | usually modest |

The estimates assume PPO learning/backprop still consumes a meaningful part of total time. Env-side improvements do not speed up neural network backprop directly.

---

## Global invariants for every fix

Do not violate these while optimizing:

1. **Observation layout must remain stable**
   - V3 obs shape stays `(num_envs, V3_OBS_DIM)` for learner obs.
   - Opponent obs shape stays `(num_envs, num_players - 1, V3_OBS_DIM)` when requested.
   - V2 opponent obs shape stays `(num_envs, num_players - 1, OBS_DIM)` only when required.

2. **Action contract must remain stable**
   - V3 policy actions stay `(num_envs, V3_MAX_NORMAL_PLANETS, 3)` for learner actions.
   - Opponent action blocks stay `(num_envs, num_opps, V3_MAX_NORMAL_PLANETS, 3)` when passed separately.
   - Existing full action tensor endpoint can remain for compatibility.

3. **Seat ordering must remain stable**
   - Opponent slot `opi=0..num_opps-1` must always correspond to absolute player seats in ascending order excluding the learner seat.
   - If learner seat changes on reset, returned opponent obs must correspond to the next step's learner seat arrangement.

4. **Self-play sampling semantics must remain stable**
   - Opponent assignment changes only on episode reset/end, unless an existing mode intentionally resamples more often.
   - Weighted opponent probabilities must match current Python behavior within expected RNG differences.

5. **Do not force CPU/GPU sync in the policy path**
   - Anything that touches logits during policy forward should remain Torch-native unless it can be done from precomputed tensors already on the same device.

6. **Benchmark before and after each fix**
   - Track rollout steps/sec, wall-clock training steps/sec, GPU utilization, CPU utilization, Python time, and Rust time if possible.
   - Benchmark at the same `num_envs`, same phase, same opponent pool, and same `n_steps`.

---

## Benchmarking harness to add before changes

Before implementing any fix, log benchmarking results now in BENCHMARKS.md.

### Files affected

- `train_v3.py`
- optional new file: `bench_v3_rollout.py`
- optional new Rust debug counters in `src/lib.rs`

### What to measure

1. `env.step_wait()` wall time.
2. Opponent inference wall time.
3. Python opponent pool dispatch wall time.
4. Rust env call wall time.
5. PPO update time separately from rollout collection.
6. Percentage of steps requiring V2 opponent observations.
7. Percentage of opponent slots assigned to:
   - V3 checkpoint opponent
   - V2 checkpoint opponent
   - V2 rule opponent
   - direct Rust rule opponent
   - direct noop
   - rust random

---

# Priority #1 — Fix mixed-rule V2 observation overproduction

## Context

`RustOrbitWarsVecEnvV3.step_wait()` has a mixed-rule path for `OpponentPoolV3` when the pool contains Rust-rule opponents. In that branch, Python calls:

```python
self.env.step_compile_train_seated_with_mixed_rule_opponents(
    self._pending_actions,
    opp_actions,
    np.asarray(rust_mask, dtype=bool),
    self._learner_indices,
    rust_name,
    self._reset_learner_indices,
    True,
)
```

The final `True` means Rust must build and return V2 opponent observations.

But V2 opponent observations are only needed when the current opponent function contains V2 opponents. The regular non-mixed path already does the correct conditional call with `self._needs_v2_opp_obs()`.

In Rust, `step_compile_train_seated_with_mixed_rule_opponents` already accepts `return_v2_opp_obs: bool`, allocates `opp_obs_v2_out` only when it is true, and only calls `fill_current_v2_opp_obs_seated()` when the buffer exists.

So this is a direct waste, not a missing Rust feature.

## What the fix should achieve

- Avoid building V2 opponent observations unless an actual V2 opponent is present.
- Avoid returning `opp_obs_v2` in the result dictionary when it is not needed.
- Preserve behavior for pools containing `V2AsV3Opponent`, V2 checkpoints, or V2 rules.
- Make the mixed-rule branch match the normal branch behavior.

## Implementation plan

### Step 1 — Replace hardcoded `True`

In `orbit_env_v3.py`, inside `RustOrbitWarsVecEnvV3.step_wait()`, change the mixed-rule branch:

```python
need_v2 = self._needs_v2_opp_obs()

result = self.env.step_compile_train_seated_with_mixed_rule_opponents(
    self._pending_actions,
    opp_actions,
    np.asarray(rust_mask, dtype=bool),
    self._learner_indices,
    rust_name,
    self._reset_learner_indices,
    need_v2,
)
```

### Step 2 — Conditional result handling

Replace unconditional V2 extraction:

```python
self._opp_obs_v2 = np.asarray(result["opp_obs_v2"], dtype=np.float32)
```

with:

```python
self._opp_obs_v2 = (
    np.asarray(result["opp_obs_v2"], dtype=np.float32)
    if need_v2
    else None
)
```

### Step 3 — Tighten `OpponentPoolV3.uses_v2_obs_pool`

Currently `OpponentPoolV3` advertises:

```python
uses_v2_obs_pool = True
```

This forces `_needs_v2_opp_obs()` to return true for every pool, even if there are no V2 entries. Replace this class-level constant with an instance-level flag:

```python
class OpponentPoolV3:
    uses_rust_rule_pool = True

    def __init__(self, entries):
        ...
        self.uses_v2_obs_pool = any(e.get("obs_version") == "v2" for e in entries)
```

This is the most important part of the fix. Without it, `need_v2 = self._needs_v2_opp_obs()` will still be true for every mixed pool.

### Step 4 — Make `OpponentPoolV3.__call__()` tolerate missing V2 obs

Keep the existing runtime error if a V2 entry is selected but `obs_v2 is None`. That remains a good safety check.

Add a debug assertion before the loop:

```python
if self.uses_v2_obs_pool and obs_v2 is None:
    raise RuntimeError("OpponentPoolV3 requires V2 obs but obs_v2 is None")
```

### Step 5 — Add a sanity log during pool creation

In `build_phase_opponent_pool_v3()`, after constructing entries, log:

```python
print(f"  [phase-opponent-pool-v3] needs_v2_obs={pool.uses_v2_obs_pool}")
```

Optional but useful for confirming the optimization is active.

## What should be avoided

- Do not remove V2 obs support globally. V2 checkpoint and V2 rule bridge phases still need it.
- Do not assume that `uses_rust_rule_pool=True` means `uses_v2_obs_pool=True`; they are independent.
- Do not leave `OpponentPoolV3.uses_v2_obs_pool = True` at the class level.
- Do not access `result["opp_obs_v2"]` when the Rust call did not request it.

## Files affected

- `orbit_env_v3.py`
  - `RustOrbitWarsVecEnvV3._needs_v2_opp_obs()`
  - `RustOrbitWarsVecEnvV3.step_wait()` mixed-rule branch
- `train_v3.py`
  - `OpponentPoolV3.__init__()`
  - `OpponentPoolV3.__call__()`
  - optional pool creation logging
- `src/lib.rs`
  - no required Rust change; endpoint already supports `return_v2_opp_obs`

## Tests

### Functional tests

1. Pool with only V3 checkpoints and one Rust rule:
   - `pool.uses_v2_obs_pool == False`
   - Rust result has no `opp_obs_v2`
   - `self._opp_obs_v2 is None`

2. Pool with V2 checkpoint/rule:
   - `pool.uses_v2_obs_pool == True`
   - Rust result includes `opp_obs_v2`
   - V2 opponent still works

3. Pool with no rust rule but V2 entries:
   - normal `step_compile_train_seated()` path still requests V2 obs

### Performance test

Run a mixed pool with no V2 entries and compare:

- before: hardcoded V2 obs creation
- after: no V2 obs creation

Expected gain: `+5%–20%` in affected mixed-rule phases.

---

# Priority #2 — Move `OpponentPoolV3` assignment and dispatch into Rust

## Context

`OpponentPoolV3` currently performs per-step and per-episode work in Python:

- Maintains `_assignments` as a NumPy array.
- Resamples assignments on episode end.
- Flattens `(batch, num_opps)` to `(batch * num_opps)`.
- Uses `np.flatnonzero()` per pool entry.
- Calls different opponent types on slices.
- Builds a full `out` action array.
- Builds `rust_mask` for Rust-rule slots.
- Stores `last_rust_rule_mask` for `RustOrbitWarsVecEnvV3.step_wait()`.

This is flexible but creates Python/NumPy overhead every rollout step.

## What the fix should achieve

Move the opponent assignment and non-neural opponent dispatch into Rust, while keeping Python responsible only for neural checkpoint forward passes.

The target architecture:

1. Rust owns per-env/per-opponent assignment IDs.
2. Rust samples/resamples assignment IDs at reset/episode end.
3. Rust directly handles:
   - `rust_random`
   - `direct_noop`
   - `rust_rule:*`
   - eventually ported V2/Python rules
4. Python handles only checkpoint entries that require model inference.
5. Python sends action blocks only for checkpoint-assigned slots.
6. Rust merges checkpoint actions and internally generated rule/noop/random actions before stepping.

## What this should not do

Do not move checkpoint neural network inference into Rust. The policy models are PyTorch/SB4 and should stay in Python.

The Rust pool should be an orchestrator and action merger, not a neural inference engine.

## Implementation plan

### Step 1 — Define a compact pool spec

In Python, convert each opponent pool entry into a Rust-readable descriptor:

```python
{
    "kind": "v3_checkpoint" | "v2_checkpoint" | "rust_rule" | "noop" | "rust_random" | "v2_rule_ported",
    "name": str | None,
    "weight": float,
    "python_slot": int | None,
    "obs_version": "v3" | "v2" | "none",
}
```

For checkpoint opponents, `python_slot` tells Python which model should receive obs for that assignment class.

For direct Rust opponents, `python_slot=None`.

### Step 2 — Add a Rust-side pool state object

In `src/lib.rs` or a new `src/opponent_pool.rs`, add a struct like:

```rust
struct OpponentPoolEntry {
    kind: OpponentKind,
    weight: f64,
    cumulative_weight: f64,
    python_slot: Option<usize>,
    rule_name: Option<String>,
}

struct RustOpponentPoolState {
    entries: Vec<OpponentPoolEntry>,
    assignments: Vec<u16>, // len = num_envs * num_opps
}
```

Either store it inside `VectorizedOrbitWarsV3` or expose a separate PyO3 class. Storing inside `VectorizedOrbitWarsV3` is simpler for rollout speed.

### Step 3 — Add Python binding methods

Add methods:

```rust
pub fn configure_opponent_pool(&mut self, pool_spec: PyObject) -> PyResult<()>;
pub fn reset_opponent_pool_assignments(&mut self) -> PyResult<()>;
pub fn resample_done_opponent_assignments(&mut self, done_mask: PyReadonlyArray1<bool>) -> PyResult<()>;
pub fn get_checkpoint_request_masks(&self) -> PyResult<PyObject>;
```

A simpler first version can avoid `get_checkpoint_request_masks()` and have Rust return masks as part of a pre-step call.

### Step 4 — Two-phase mixed checkpoint step

Because Python still needs to run checkpoint inference, use a two-phase pattern:

#### Phase A: Rust prepares requests

Python calls:

```python
req = self.env.prepare_mixed_pool_opponent_requests(
    self._learner_indices,
    need_v2_obs,
)
```

Rust returns:

- V3 obs for checkpoint slots that need V3 obs.
- V2 obs for checkpoint slots that need V2 obs.
- mapping arrays that identify `(env_idx, opponent_slot, entry_id, python_slot)`.

#### Phase B: Python runs checkpoint models

Python groups requests by `python_slot` and calls each checkpoint model once on a compact batch.

#### Phase C: Rust steps env

Python sends back checkpoint actions plus mapping arrays:

```python
result = self.env.step_mixed_pool_with_checkpoint_actions(
    learner_actions,
    checkpoint_actions,
    checkpoint_mapping,
    learner_indices,
    reset_learner_indices,
    return_v2_opp_obs,
)
```

Rust generates actions for direct Rust entries internally and merges checkpoint actions according to the mapping.

### Step 5 — Simpler intermediate version

Before implementing the full two-phase design, do this simpler version:

- Keep Python `OpponentPoolV3` assignments.
- But add a Rust endpoint that receives:
  - `learner_actions`
  - `opponent_actions`
  - `assignment_ids`
  - `rust_rule_entry_names`
  - `rust_rule_mask` or `entry_kind_per_slot`
- Rust handles `rust_rule`, `noop`, and later `rust_random` slots.

This removes some Python action assembly but keeps Python as pool owner.

### Step 6 — Support multiple Rust rule names

Current mixed pool effectively supports only one direct Rust rule name at a time. The build code still prevents multiple `rust_rules` inside `self_pool` and stores one `rust_rule_name`.

The Rust-side pool should allow each assignment slot to refer to its own rule ID:

```rust
if entry.kind == OpponentKind::RustRule {
    let rule_agent = rule_registry[entry.rule_id];
    let moves = rule_agent.act(env, seat, &pre_caches.base);
}
```

This lets you mix `pressure`, `greedy_expand`, `bleed_basic`, etc., in one pool without Python branching.

## What should be avoided

- Do not call a Python function once per env or once per opponent slot. Group checkpoint calls by model.
- Do not return full opponent obs for Rust-only slots. That defeats the purpose.
- Do not move PyTorch checkpoint inference into Rust.
- Do not change assignment frequency accidentally. Current behavior resamples on reset/end, not every step.
- Do not break determinism too early. If Rust RNG replaces NumPy RNG for assignments, expect different trajectories. That is acceptable only if you document it and validate distribution weights.

## Files affected

- `train_v3.py`
  - `OpponentPoolV3`
  - `build_phase_opponent_pool_v3()`
  - `resolve_gen_opponent()`
- `orbit_env_v3.py`
  - `RustOrbitWarsVecEnvV3.step_wait()`
  - opponent obs/request handling
- `src/lib.rs`
  - new V3 opponent-pool methods
  - new mixed-pool step endpoint
- likely new Rust file:
  - `src/opponent_pool.rs`
- `src/rule_agents.rs`
  - rule lookup by ID/name

## Tests

1. Assignment distribution test:
   - configure weights `[0.1, 0.3, 0.6]`
   - sample many assignments
   - verify approximate frequencies

2. Resampling test:
   - only done envs receive new assignment IDs
   - non-done env assignments stay unchanged

3. Shape test:
   - 2p and 4p
   - fixed learner seat and random learner seat

4. Mixed pool parity test:
   - create a pool with one checkpoint, one Rust rule, one noop
   - compare old Python pool vs new Rust pool at the level of legal action shapes and non-crashing rollouts

5. Performance test:
   - large `num_envs`, mixed pool with low checkpoint fraction
   - expected gain: `+10%–35%` for rollout collection

---

# Priority #3 — Port all Python rule opponents to Rust

## Context

V2 `orbit_env.py` contains many vectorized Python/NumPy rule opponents. V3 training can wrap V2 rules through `V2AsV3Opponent`, which requires V2 observations and Python rule execution.

This path is expensive because it may require:

- V2 opponent obs generation from Rust.
- Python/NumPy action-mask computation.
- Python rule scoring logic.
- V2-to-V3 action conversion.
- Returning actions to Rust.

Rust already has a `rule_agents` module and direct V3 rule fast paths. The best long-term fix is to port all training-used Python rules into Rust.

## What the fix should achieve

- Every rule used by curricula should be callable as `rust_rule:<name>`.
- V2 rule entries in self-play pools should be replaced by native Rust V3 rule entries where behavior-equivalent or behavior-close.
- Python rule execution should disappear from the hot path.
- V2 obs generation should not be needed for rule-only phases.

## Implementation plan

### Step 1 — Inventory Python rules actually used

From `train_v3.py`, inspect:

- `V2_RULE_NAMES`
- `phase[...]["opponents"]`
- self-pool `v2_rules`
- legacy `rule_agents`

From `orbit_env.py`, inventory `RULE_BASED_OPPONENTS` and all helper functions they call.

Create a table:

| Python rule | Used in V3 phase? | Used in V2 phase? | Port priority | Rust equivalent |
|---|---:|---:|---:|---|
| `noop` | yes/no | yes/no | high/med/low | `direct_noop` |
| `random` | yes/no | yes/no | high | `rust_random` |
| `starter` | yes/no | yes/no | high | `rust_rule:starter` |
| ... | ... | ... | ... | ... |

### Step 2 — Port shared helper logic

Most Python rules rely on common helpers:

- opponent views
- action masks
- feature reads
- target filtering
- source filtering
- best target selection
- distance scoring
- bucket selection

In Rust, create helper methods in `src/rule_agents.rs`:

```rust
struct RuleContext<'a> {
    env: &'a OrbitEnv,
    viewer: i32,
    caches: &'a StepCaches or V3StepCachesBase,
}

struct CandidateMove {
    source_planet_id: usize,
    target_planet_id: usize,
    target_angle: f64,
    ships: f64,
}
```

Then implement reusable utilities:

```rust
fn my_sources(ctx: &RuleContext) -> Vec<usize>;
fn valid_targets(ctx: &RuleContext, source_idx: usize) -> Vec<usize>;
fn nearest_target_by_distance(...);
fn weakest_target(...);
fn strongest_source(...);
fn bucket_to_ship_count(...);
```

### Step 3 — Port high-value rules first

Suggested order:

1. Rules currently named directly in V3 phases.
2. Rules used in self-pool `v2_rules` / `rule_agents`.
3. Rules used often in older `train_self_play_aut_updated.py` phases.
4. Rare/novel rules.

### Step 4 — Register Rust rules

In `src/rule_agents.rs`, expose names through `get_rule_agent(name)`.

Make sure these names match training specs exactly:

```text
rust_rule:pressure
rust_rule:greedy_expand
rust_rule:bleed_basic
rust_rule:bleed_03b
rust_rule:bleed_03h
...
```

### Step 5 — Update training specs

Replace:

```python
{"type": "v2_rule", "name": "starter"}
```

with:

```python
{"type": "rust_rule", "name": "starter"}
```

Or replace self-pool `v2_rules` with `rust_rules` once mixed-pool supports multiple Rust rules.

## What should be avoided

- Do not port rules by reading normalized obs if Rust can use raw env state. Raw env state is faster and avoids reverse-normalization errors.
- Do not require V2 obs just to mimic V2 rule behavior.
- Do not accidentally change launch legality. Use Rust's compile/action helpers or the same validity checks used by the env.
- Do not overfit parity to random details. For stochastic rules, match behavior distribution, not exact NumPy RNG sequences.
- Do not keep duplicate Python and Rust names without clear mapping; that causes curriculum confusion.

## Files affected

- `src/rule_agents.rs`
  - new/ported rule implementations
- `src/lib.rs`
  - rule-agent endpoint support if new names or multiple mixed rules are added
- `orbit_env.py`
  - only for reference/parity tests; do not expand hot path
- `orbit_env_v3.py`
  - direct rule path already exists
- `train_v3.py`
  - replace V2 rule specs with Rust rule specs
- `train_self_play_aut_updated.py`
  - optional legacy phase cleanup

## Tests

1. Rule legality test:
   - For each ported rule, sample many boards.
   - Compile actions in Rust.
   - Assert no invalid source/target panics and invalid rate is acceptable.

2. Behavioral smoke test:
   - Run `N` episodes against `direct_noop` and `rust_random`.
   - Compare win rate / launches per step / captures to Python rule baseline where applicable.

3. Speed test:
   - Python V2 rule pool vs equivalent Rust rule pool.
   - Expected gain: `1.3x–2.5x` rollout speed for rule-heavy phases.

---

# Priority #4 — Add a split-action Rust endpoint for Python checkpoint opponents

## Context

In the normal V3 Python wrapper path, `step_wait()` currently builds a full action tensor:

```python
self._nn_buf.fill(0.0)
self._nn_buf[self._env_indices, self._learner_indices] = self._pending_actions
...
self._nn_buf[self._env_indices[:, None], self._opponent_abs_seats] = opp_actions

result = self.env.step_compile_train_seated(
    self._nn_buf,
    self._learner_indices,
    self._reset_learner_indices,
    self._needs_v2_opp_obs(),
)
```

This costs Python/NumPy time every step:

- zero-fill full `(num_envs, num_players, 44, 3)` buffer
- scatter learner actions into absolute seats
- scatter opponent actions into absolute seats
- pass a larger full tensor into Rust
- Rust then loops over absolute player seats again

Rust already has a split-style endpoint for mixed-rule opponents:

```rust
step_compile_train_seated_with_mixed_rule_opponents(
    learner_actions,
    opponent_actions,
    rust_rule_mask,
    learner_indices,
    agent_name,
    reset_learner_indices,
    return_v2_opp_obs,
)
```

So the pattern already exists.

## What the fix should achieve

Add a general split endpoint for non-mixed Python checkpoint opponents:

```python
result = self.env.step_compile_train_seated_split_actions(
    learner_actions,
    opponent_actions,
    learner_indices,
    reset_learner_indices,
    return_v2_opp_obs,
)
```

Where:

- `learner_actions` shape is `(num_envs, V3_MAX_NORMAL_PLANETS, 3)`
- `opponent_actions` shape is `(num_envs, num_opps, V3_MAX_NORMAL_PLANETS, 3)`
- Rust maps opponent slot `opi` to absolute player seat by skipping the learner seat
- Rust compiles learner and opponent action rows into internal `action_bufs`

## Implementation plan

### Step 1 — Add Rust method

In `src/lib.rs`, add:

```rust
#[pyo3(signature = (
    learner_actions,
    opponent_actions,
    learner_indices,
    reset_learner_indices=None,
    return_v2_opp_obs=false
))]
pub fn step_compile_train_seated_split_actions<'py>(
    &mut self,
    py: Python<'py>,
    learner_actions: PyReadonlyArray3<f32>,
    opponent_actions: PyReadonlyArray4<f32>,
    learner_indices: PyReadonlyArray1<i64>,
    reset_learner_indices: Option<PyReadonlyArray1<i64>>,
    return_v2_opp_obs: bool,
) -> PyResult<PyObject> {
    ...
}
```

Use the mixed-rule endpoint as the template, but remove `rust_rule_mask` and `agent_name`.

### Step 2 — Validate shapes

Check:

```rust
learner_actions.shape() == [num_envs, V3_MAX_NORMAL_PLANETS, 3]
opponent_actions.shape() == [num_envs, num_opps, V3_MAX_NORMAL_PLANETS, 3]
learner_indices.len() == num_envs
reset_learner_indices.len() == num_envs if provided
```

### Step 3 — Compile actions by seat

Inside each env loop:

```rust
let learner_idx = learner_idx_slice[env_idx] as usize;

// initialize action_bufs no-op
let mut action_bufs: [[f64; ACTION_DIM]; 4] = [[0.0; ACTION_DIM]; 4];
for p in 0..num_agents {
    for a in 0..MAX_ACTIONS {
        action_bufs[p][a * 3] = -1.0;
    }
}

// learner
let learner_invalid = env.compile_v3_action_row_with_caches(
    learner_idx as i32,
    learner_nn,
    &mut action_bufs[learner_idx],
    &pre_caches,
);

// opponents
let mut opi = 0;
for p in 0..num_agents {
    if p == learner_idx { continue; }
    let base = opi * V3_ACTION_DIM;
    env.compile_v3_action_row_with_caches(
        p as i32,
        &opp_nn[base..base + V3_ACTION_DIM],
        &mut action_bufs[p],
        &pre_caches,
    );
    opi += 1;
}
```

This is exactly the logic used in the mixed-rule endpoint when `rust_mask[opi] == false`.

### Step 4 — Return same dictionary as normal endpoint

Return keys must match `step_compile_train_seated()`:

- `obs`
- `opp_obs`
- `opp_obs_v2` only if requested
- `reward`
- `done`
- `terminated`
- `truncated`
- `is_success`
- `terminal_obs`
- `learner_metrics`

### Step 5 — Update Python wrapper

In `orbit_env_v3.py`, in the normal Python-opponent path, replace:

```python
self._nn_buf[self._env_indices[:, None], self._opponent_abs_seats] = opp_actions
result = self.env.step_compile_train_seated(self._nn_buf, ...)
```

with:

```python
result = self.env.step_compile_train_seated_split_actions(
    self._pending_actions,
    opp_actions,
    self._learner_indices,
    self._reset_learner_indices,
    self._needs_v2_opp_obs(),
)
```

Keep `_nn_buf` only for fallback/debug or remove it after parity testing.

### Step 6 — Retain the full tensor endpoint

Do not delete `step_compile_train_seated()` immediately. Keep it for:

- compatibility
- parity testing
- quick fallback if split endpoint has a bug

Add a wrapper flag:

```python
use_split_actions: bool = True
```

or an env var:

```python
OW_V3_SPLIT_ACTIONS=1
```

## What should be avoided

- Do not change opponent slot ordering.
- Do not pass opponent actions in absolute-seat order unless the endpoint name and docs say so.
- Do not delete `_opponent_abs_seats` until Priority #8 is done; it may still be needed for Python logic.
- Do not remove the old endpoint until rollout parity is confirmed.
- Do not use this endpoint for direct `rust_random` / `direct_noop` / `rust_rule:*` paths; those specialized paths should remain faster.

## Files affected

- `src/lib.rs`
  - new `step_compile_train_seated_split_actions` method
- `orbit_env_v3.py`
  - `RustOrbitWarsVecEnvV3.step_wait()` normal Python-opponent branch
  - possibly remove/reduce `_nn_buf` usage
- optional tests:
  - `test_v3_split_actions.py`

## Tests

1. Shape tests for 2p and 4p.
2. Fixed learner seat parity:
   - old full-buffer endpoint vs new split endpoint with same actions.
3. Random learner seat parity:
   - verify opponent slot-to-seat mapping.
4. V2 obs flag test:
   - split endpoint returns `opp_obs_v2` only when requested.
5. Performance test:
   - expected gain: `+2%–8%` rollout speed for checkpoint opponent paths.

---

# Priority #5 — Reduce Python/Torch action-mask recomputation

## Context

V3 action masking currently happens inside the PyTorch policy path:

```python
def _action_masks_torch_v3(obs):
    mine, enemy = _blocks_torch(obs)
    src_active = mine[:, :, 0] > 0
    all_active = torch.cat([mine[:, :, 0] > 0, enemy[:, :, 0] > 0], dim=1)
    target_valid = all_active[:, None, :].expand(-1, V3_MAX_NORMAL_PLANETS, -1).clone()
    eye = torch.eye(V3_MAX_NORMAL_PLANETS, dtype=torch.bool, device=obs.device)[None, :, :]
    target_valid[:, :, :V3_MAX_NORMAL_PLANETS].masked_fill_(eye, False)
    can_launch = src_active & target_valid.any(dim=2)
    return can_launch, target_valid
```

Then:

```python
def apply_action_masks_torch_v3(action_logits, obs):
    masked = action_logits.reshape(...).clone()
    can_launch, target_valid = _action_masks_torch_v3(obs)
    masked[:, :, 1].masked_fill_(~can_launch, MASK_FILL_VALUE)
    masked[:, :, 2].masked_fill_(~can_launch, MASK_FILL_VALUE)
    target.masked_fill_(~target_valid, MASK_FILL_VALUE)
    return masked.reshape(batch, -1)
```

This work is repeated during:

- rollout action selection
- opponent checkpoint inference
- PPO minibatch training forward passes
- log-prob / entropy evaluations

The expensive part is not just source-mask construction. It is repeatedly building a `(batch, 44, 88)` boolean target mask and cloning/masking logits.

## Important warning

Do **not** simply move this whole operation into Rust and call Rust from inside `policy.forward()`.

If the model/logits are on CUDA, a Rust call would require CPU/GPU synchronization and data transfer. That can be slower than the current Torch implementation.

This priority is about reducing recomputation, not blindly moving GPU-adjacent logic to Rust.

## What the fix should achieve

- Avoid rebuilding masks from full observation tensors more often than necessary.
- Avoid allocating `torch.eye()` every call.
- Avoid constructing full target masks when a compact representation is enough.
- Reuse rollout-time masks during PPO training when possible.
- Keep masking on-device when logits are on GPU.

## Implementation options

### Option A — Cache static self-eye mask as a buffer

In the policy class, register or store:

```python
self._source_eye_mask = torch.eye(V3_MAX_NORMAL_PLANETS, dtype=torch.bool)[None, :, :]
```

Move it to the current device as needed:

```python
eye = self._source_eye_mask.to(obs.device)
```

Better:

```python
if self._eye_device != obs.device:
    self._eye = self._eye_cpu.to(obs.device)
```

This avoids recreating `torch.eye()` each forward.

Expected gain: small but safe.

### Option B — Derive mask from compact obs fields only

The current mask only needs:

- mine active flags: `mine[:, :, 0] > 0`
- enemy active flags: `enemy[:, :, 0] > 0`

Instead of passing full obs to mask builder, extract active flags once in the feature extractor or policy forward and pass them to the distribution.

Target representation:

```python
src_active:  (B, 44) bool
all_active:  (B, 88) bool
```

Then build masks from those flags.

### Option C — Add compact mask fields to Rust observation

Rust can write compact mask-related fields into the obs or a side tensor:

- `src_active_mask`: `(B, 44)` bool or uint8
- `target_active_mask`: `(B, 88)` bool or uint8

Then PyTorch can use these directly.

Caution: if the side tensor is returned from the env as NumPy, it still needs to move to GPU during policy forward. This is useful mostly if the rollout buffer stores it and batch-loads it together with obs.

### Option D — Store masks in rollout buffer

This is the highest-impact version but requires SB4 changes.

During rollout collection:

1. Rust returns compact masks for each obs.
2. VecEnv passes masks in `infos` or a side channel.
3. Rollout buffer stores masks with observations.
4. During PPO minibatch training, policy receives `obs` plus precomputed masks.

This avoids recomputing masks during training epochs, which can be significant because each collected rollout sample is reused across multiple PPO epochs.

This requires changes in the local `sb4` fork.

### Option E — Lazy target mask in distribution

Avoid materializing full `target_valid` when possible.

Because the target rule is simple:

```text
valid target = target_active AND NOT self-target for mine target slot same as source slot
```

You can mask target logits in two steps:

```python
target_logits.masked_fill_(~all_active[:, None, :], MASK_FILL_VALUE)
target_logits[:, :, :44].diagonal(dim1=1, dim2=2).fill_(MASK_FILL_VALUE)
```

This removes the explicit full `(B, 44, 88)` boolean mask clone.

Likely best immediate PyTorch-only improvement:

```python
def apply_action_masks_torch_v3_fast(action_logits, obs):
    batch = action_logits.shape[0]
    masked = action_logits.reshape(batch, 44, LOGITS_PER_PLANET).clone()

    mine, enemy = _blocks_torch(obs)
    src_active = mine[:, :, 0] > 0
    all_active = torch.cat([src_active, enemy[:, :, 0] > 0], dim=1)

    target = masked[:, :, LAUNCH_CHOICES:LAUNCH_CHOICES + TARGET_INDEX_DIM]
    target.masked_fill_(~all_active[:, None, :], MASK_FILL_VALUE)

    # Self-target invalidation for mine block target k == source slot s.
    diag = target[:, :, :44].diagonal(dim1=1, dim2=2)
    diag.fill_(MASK_FILL_VALUE)

    can_launch = src_active & all_active.any(dim=1, keepdim=True)
    # More exact: can launch if there is any target not equal to self.
    # If only active target is self, source cannot launch.
    # With 88 target slots, calculate exact condition if needed.

    masked[:, :, 1].masked_fill_(~can_launch, MASK_FILL_VALUE)
    masked[:, :, 2].masked_fill_(~can_launch, MASK_FILL_VALUE)
    return masked.reshape(batch, -1)
```

Need to preserve exact `can_launch` semantics. The exact version can be:

```python
num_active_targets = all_active.sum(dim=1)
can_launch = src_active & ((num_active_targets[:, None] - src_active.long()) > 0)
```

That matches the current “any valid target after self-target removed” rule.

## What should be avoided

- Do not call Rust from inside Torch policy forward.
- Do not move logits to CPU for masking.
- Do not change invalid action semantics.
- Do not use `MASK_FILL_VALUE = -inf` unless categorical distribution is verified stable; current `-1e9` is safer.
- Do not mask pct logits for no-op if current distribution semantics expect pct entropy weighted by launch probability.
- Do not skip self-target masking.

## Files affected

- `orbit_env_v3.py`
  - `_action_masks_torch_v3()`
  - `apply_action_masks_torch_v3()`
  - `OrbitWarsTransformerPolicyV3` if mask buffers are added
- local `sb4` fork
  - only if implementing rollout-buffer mask storage
- `src/lib.rs`
  - only if returning compact masks from Rust
- `env_v3.rs`
  - only if mask-writing helpers are added to V3 cache/obs pipeline

## Tests

1. Mask parity test:
   - Generate random valid obs batches.
   - Compare old and new masked logits positions.
   - Assert invalid positions match exactly.

2. Distribution stability test:
   - No NaNs in logits, probabilities, entropy, log prob.

3. Training smoke test:
   - Run short PPO training with CUDA and CPU.

4. Performance test:
   - Compare policy forward time for batch sizes matching rollout and PPO minibatches.
   - Expected gain:
     - GPU: `+1%–5%`
     - CPU: `+5%–15%`

---

# Priority #6 — Move V2↔V3 opponent action conversion to Rust

## Context

`orbit_env_v3.py` contains conversion wrappers:

- `V2AsV3Opponent`
- `V3AsV2Opponent`

`V2AsV3Opponent.__call__()` runs a V2 model/rule, then converts V2 actions into V3 actions in Python:

```python
v3[:, :, 0] = np.where(v2[:, :, 0] >= 0.5, 2.0, 0.0)
v3[:, :, 1] = v2[:, :, 1]
v3[:, :, 2] = np.clip(v2[:, :, 2] + 1.0, 1.0, 4.0)
```

`V3AsV2Opponent.__call__()` does the reverse conversion with NumPy operations.

This is not the largest cost, but it is per-step overhead when V2 opponents are active.

## What the fix should achieve

- Let Python V2 opponents return V2 actions directly.
- Pass V2 action blocks to Rust.
- Rust converts V2 action rows while compiling/merging actions.
- Avoid intermediate full V3 action array allocation for V2 opponents.

## Implementation plan

### Step 1 — Add Rust conversion helpers

In `src/lib.rs` or `src/env_v3.rs`, implement:

```rust
fn convert_v2_action_triplet_to_v3(launch: f32, target: f32, bucket: f32) -> [f32; 3] {
    let v3_launch = if launch >= 0.5 { 2.0 } else { 0.0 };
    let v3_target = target;
    let v3_bucket = (bucket + 1.0).clamp(1.0, 4.0);
    [v3_launch, v3_target, v3_bucket]
}
```

And reverse if still needed:

```rust
fn convert_v3_action_triplet_to_v2(...)
```

### Step 2 — Add mixed action format endpoint

Add an endpoint that receives:

- V3 learner actions
- V3 opponent actions for V3 checkpoint entries
- V2 opponent actions for V2 entries
- mapping/format array per opponent slot

Possible format:

```rust
enum OppActionFormat {
    V3 = 0,
    V2 = 1,
    RustRule = 2,
    Noop = 3,
    Random = 4,
}
```

For simpler implementation, use an `int32` array from Python:

```python
action_format: np.ndarray[int32]  # shape (num_envs, num_opps)
```

### Step 3 — First-stage Python wrapper change

In `OpponentPoolV3.__call__()` or its replacement:

- For V2 entries, store V2 output in `v2_actions` buffer.
- Mark `action_format == V2`.
- Do not allocate `v3` for those entries.

### Step 4 — Compile V2 actions directly

Inside Rust env loop:

```rust
if action_format[opi] == V2 {
    convert each triplet into temporary V3 row or compile V2 row directly
} else {
    compile_v3_action_row_with_caches(...)
}
```

Best version: avoid building a V3 row and add a dedicated `compile_v2_action_row_as_v3_with_caches()` helper.

## What should be avoided

- Do not change V2 action semantics. Keep launch threshold and bucket mapping exactly the same unless deliberately changing policy compatibility.
- Do not require V2 opponents to output V3 actions after this fix.
- Do not mix V2/V3 action buffers without an explicit format map.
- Do not remove the Python conversion until Rust parity tests pass.

## Files affected

- `orbit_env_v3.py`
  - `V2AsV3Opponent`
  - `V3AsV2Opponent`
  - opponent pool/action assembly
- `train_v3.py`
  - `OpponentPoolV3` format metadata
- `src/lib.rs`
  - new conversion helpers and mixed-format endpoint
- possibly `src/env_v3.rs`
  - action compilation helper

## Tests

1. Conversion parity test:
   - Random V2 action tensor.
   - Python conversion vs Rust conversion.
   - Exact equality for integer-like fields after clipping.

2. Mixed V2/V3 opponent test:
   - one V2 checkpoint/rule and one V3 checkpoint in same pool.
   - verify no shape mismatch and stable rollout.

3. Performance test:
   - V2 opponent-heavy pool.
   - expected gain: `+1%–5%` normally, higher if V2 rule conversion/allocation was large.

---

# Priority #7 — Move/minimize info dict and episode metric work

## Context

`RustOrbitWarsVecEnvV3._build_infos()` runs every `step_wait()`.

With `minimal_infos=False`, Python:

- increments per-env episode step counters
- converts `learner_metrics`
- accumulates invalid/noop/launch/capture/loss counters
- creates `infos = [{} for _ in range(num_envs)]`
- loops over every env and checks `done`
- writes terminal observation and episode metrics on done
- resets accumulators on done

With `minimal_infos=True`, it still creates `[{} for _ in range(num_envs)]` every step, but avoids metric accumulation and terminal handling unless some env is done.

For large `num_envs`, even simple Python list/dict work can matter.

## What the fix should achieve

- Keep training-compatible info output.
- Avoid per-env Python metric accumulation where possible.
- Avoid building expensive info dictionaries unless needed.
- Prefer Rust-side episode accumulators and only emit done rows.

## Implementation plan

### Step 1 — Default `minimal_infos=True` for training

If current training does not require every metric during every rollout, change the default in training env construction to:

```python
minimal_infos=True
```

Keep a CLI flag:

```text
--full-infos
```

or env var:

```text
OW_FULL_INFOS=1
```

for metric-heavy debug runs.

### Step 2 — Move episode accumulators into Rust

In `VectorizedOrbitWarsV3`, add per-env learner metric accumulators:

```rust
struct EpisodeMetrics {
    steps: u32,
    invalid: u32,
    noop: u32,
    launches: u32,
    captures: u32,
    losses: u32,
}

episode_metrics: Vec<EpisodeMetrics>
```

Update metrics inside Rust step functions, where per-step `metrics_slot` is already computed.

### Step 3 — Return done-only episode metrics

Instead of returning full `learner_metrics` every step and accumulating in Python, return:

```python
result["episode_metrics_done_indices"]
result["episode_metrics"]
```

where `episode_metrics` only contains rows for envs that ended this step.

Example shape:

```text
done_indices: (num_done,)
episode_metrics: (num_done, 6)
  [steps, invalid, noop, launches, captures, losses]
```

### Step 4 — Keep current `learner_metrics` behind debug flag

For compatibility:

```rust
include_step_metrics: bool = false
```

When false, do not allocate/return full `metrics_out`.

### Step 5 — Reduce Python info creation

If SB4 requires a list of dicts per env, Python still has to return `[{} for _ in range(num_envs)]`. But the content can be minimal.

For done envs only:

```python
infos = [{} for _ in range(self.num_envs)]
for row, i in enumerate(done_indices):
    infos[i]["terminal_observation"] = terminal_obs[i].copy()
    infos[i]["is_success"] = bool(is_success[i])
    infos[i]["invalid_action_rate"] = invalid / steps
    ...
```

The key improvement is not looping and accumulating all metrics every step in Python.

## What should be avoided

- Do not remove `terminal_observation`; VecNormalize/SB4 often depend on it.
- Do not remove `TimeLimit.truncated` if current wrappers expect it.
- Do not remove `is_success` if callbacks or monitor logs use it.
- Do not break `VecMonitor` episode info keys without updating `EPISODE_INFO_KEYS`.
- Do not make full metrics impossible; keep a debug/full-info mode.

## Files affected

- `orbit_env_v3.py`
  - `_build_infos()`
  - constructor default or training env creation
- `src/lib.rs`
  - add Rust episode accumulators
  - return done-only metrics
- `train_v3.py`
  - env construction flags
  - `EPISODE_INFO_KEYS` if keys change
- `mode_logging_callback.py`
  - if it expects exact metric presence

## Tests

1. `minimal_infos=True` smoke training.
2. `minimal_infos=False` full metric logging training.
3. Done env info test:
   - terminal obs present
   - is_success present
   - TimeLimit.truncated present when appropriate
4. VecNormalize + VecMonitor compatibility test.
5. Performance test:
   - expected gain: `+2%–8%` at high env counts.

---

# Priority #8 — Move learner-seat sampling and opponent-seat mapping fully into Rust

## Context

`RustOrbitWarsVecEnvV3` currently manages learner seats in Python:

```python
def _sample_learner_seats(self, num_envs):
    if self.learner_seat_mode == "fixed_0":
        return self._fixed_learner_indices
    return np.random.randint(0, 2, size=(num_envs,), dtype=np.int64)
```

It also updates opponent absolute seats in Python:

```python
def _update_opponent_seats(self):
    for i, learner in enumerate(self._learner_indices):
        seats = [p for p in range(self.num_players) if p != int(learner)]
        self._opponent_abs_seats[i, :len(seats)] = seats
```

This work is small, but it is per-step/per-reset and it blocks cleaner Rust-side opponent-pool ownership.

## What the fix should achieve

- Rust owns current learner seat per env.
- Rust samples next learner seat on reset when requested.
- Rust maps opponent slot to absolute seat internally.
- Python does not need `_learner_indices`, `_reset_learner_indices`, or `_opponent_abs_seats` for direct Rust paths.
- Python can still read learner indices for debugging if needed.

## Implementation plan

### Step 1 — Add learner-seat mode to Rust env

In `VectorizedOrbitWarsV3`, add:

```rust
enum LearnerSeatMode {
    Fixed0,
    Random01,
}

learner_seat_mode: LearnerSeatMode,
learner_indices: Vec<i64>,
next_reset_learner_indices: Vec<i64>,
```

Expose setter:

```rust
pub fn set_learner_seat_mode(&mut self, mode: &str) -> PyResult<()>;
```

### Step 2 — Move sampling into Rust

Use a deterministic Rust RNG stream separate from env physics and opponent action RNG.

Do not reuse physics RNG. Seat sampling should not perturb board generation or comet paths.

Add:

```rust
fn sample_reset_learner_indices(&mut self) {
    match self.learner_seat_mode {
        Fixed0 => fill 0,
        Random01 => sample 0 or 1 for each env,
    }
}
```

### Step 3 — Internal opponent seat mapping helper

Add a helper:

```rust
fn opponent_abs_seat(num_agents: usize, learner_idx: usize, opi: usize) -> usize {
    let mut count = 0;
    for p in 0..num_agents {
        if p == learner_idx { continue; }
        if count == opi { return p; }
        count += 1;
    }
    unreachable!()
}
```

Use this everywhere Rust receives opponent-slot ordered actions.

### Step 4 — New step endpoints without learner arrays

After the Rust state is trusted, add variants:

```rust
step_compile_train_split_actions_stateful(
    learner_actions,
    opponent_actions,
    return_v2_opp_obs,
)
```

Rust uses internally stored `learner_indices` and samples/uses `next_reset_learner_indices` after done.

### Step 5 — Python wrapper simplification

Eventually remove or de-emphasize:

- `_learner_indices`
- `_reset_learner_indices`
- `_opponent_abs_seats`
- `_update_opponent_seats()`
- `_sample_learner_seats()`

But keep read-only debug methods:

```python
self.env.get_learner_indices()
```

### Step 6 — Compatibility bridge

During transition, keep existing endpoints that accept learner arrays. This lets you compare stateful Rust seat management against Python seat management.

## What should be avoided

- Do not use env physics RNG for seat sampling.
- Do not change random seat support from `random_0_1` to all 4 seats unless intentionally changing training. Current code samples only seats 0 or 1 in 4-player mode.
- Do not break opponent obs ordering.
- Do not remove Python learner arrays until all step paths use the Rust-owned state.
- Do not let auto-reset write obs for the wrong next learner seat.

## Files affected

- `src/lib.rs`
  - learner seat state
  - stateful reset/step endpoints
- `orbit_env_v3.py`
  - remove/simplify learner-seat arrays after transition
- `train_v3.py`
  - pass learner seat mode once during env construction
- `orbit_env.py`
  - optional V2 equivalent later

## Tests

1. Fixed seat parity:
   - Rust stateful mode always learner seat 0.

2. Random seat distribution:
   - for 4p `random_0_1`, only seats 0 and 1 occur.
   - approximate 50/50 distribution.

3. Opponent obs ordering:
   - for each learner seat, opponent slots map to expected absolute seats.

4. Auto-reset test:
   - when done and auto-reset, returned obs corresponds to reset learner seat.

5. Performance test:
   - expected gain: `+1%–4%` by itself, but it enables cleaner Priority #2.

---

# Definition of done

This project should be considered complete when:

1. Training works with:
   - direct `rust_random`
   - direct `direct_noop`
   - direct `rust_rule:*`
   - mixed V3 checkpoint + Rust rule pool
   - mixed V3 checkpoint + V2 checkpoint/rule pool
   - 2-player and 4-player modes
   - fixed learner and `random_0_1` learner modes

2. The wrapper no longer builds a full `_nn_buf` in the normal checkpoint-opponent path.

3. Mixed pools do not request V2 obs unless they contain V2 entries.

4. Rule-heavy phases use Rust rules rather than Python/V2 rules.

5. Policy masking has no behavior drift and no new NaN risk.

6. `VecMonitor`, `VecNormalize`, and callbacks still receive required terminal info.

7. Benchmarks show measurable speedup:
   - at least `+30%` rollout speed in current mixed V3 self-play phases, or a profiling explanation if not
   - substantially larger gains in rule-heavy phases

---

# Rollback strategy

Each change should have a fallback flag:

| Change | Suggested flag |
|---|---|
| split action endpoint | `OW_V3_SPLIT_ACTIONS=0/1` |
| conditional V2 obs | keep old hardcoded mode behind debug only if needed |
| Rust-side pool | `OW_V3_RUST_POOL=0/1` |
| full info metrics | `OW_FULL_INFOS=0/1` |
| fast Torch mask | `OW_V3_FAST_MASK=0/1` |
| Rust learner seats | `OW_V3_RUST_SEATS=0/1` |

Do not remove the old code path until speed and behavior have been validated over several short training runs.

---

# Expected boost summary

| Priority | Fix | Estimated rollout boost | Risk |
|---:|---|---:|---|
| 1 | Conditional V2 obs in mixed-rule pools | `+5%–20%` in affected phases | Low |
| 2 | Rust-owned opponent pool dispatch | `+10%–35%` in mixed pools | Medium/High |
| 3 | Port Python rules to Rust | `1.3x–2.5x` in rule-heavy phases | Medium |
| 4 | Split-action Rust endpoint | `+2%–8%` | Low/Medium |
| 5 | Reduce Torch mask recomputation | GPU `+1%–5%`, CPU `+5%–15%` | Medium |
| 6 | Rust V2/V3 action conversion | `+1%–5%` when V2 opponents active | Medium |
| 7 | Minimize info dict/metrics work | `+2%–8%` at high env counts | Low/Medium |
| 8 | Rust learner-seat state/mapping | `+1%–4%` directly; enables #2 | Medium |
