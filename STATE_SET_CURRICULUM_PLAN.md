# State-Set Curriculum Plan

Status: implemented and first conservative evaluation completed. Emmanuel gave go-ahead for implementation and runs.

## 1. Executive Summary

The research idea is to train Orbit Wars from a deliberately curated distribution of restored game states, not only from fresh episode starts. The closest transferable idea from Suarez's PufferLib commit is a "state set" curriculum: store full environment states from rollouts, assign each stored state a learning-signal priority, and start a fraction of future rollout environments from sampled high-signal states.

This is not classic off-policy replay. PPO must still collect fresh actions, log probabilities, rewards, values, and advantages after the restored state using the current policy. The buffer only reuses starting states. That keeps the PPO update on-policy with respect to actions sampled after restore, while intentionally changing the start-state distribution.

The implementation should be treated as environment infrastructure first and PPO tuning second. If restored states are semantically wrong, the agent can train very confidently on corrupted worlds.

## 2. Consulted References

- Suarez/PufferLib inspiration: https://github.com/PufferAI/PufferLib/commit/8062a677193142dbd599dd3db9d15420af6fc36c
  - Direct commit check after internet was restored confirmed the transferable surface: `state_buffer_size`, `cl_frac`, `warmup_states`, priority/exploration controls, state sampling/debug metrics, and environment reset-to-stored-state behavior.
- Prioritized Experience Replay: https://arxiv.org/abs/1511.05952
- Reverse Curriculum Generation for RL: https://arxiv.org/abs/1707.05300
- Generalized Advantage Estimation: https://arxiv.org/abs/1506.02438
- Local Orbit Wars Rust/Python stack:
  - `src/env.rs`
  - `src/lib.rs`
  - `src/env_v3.rs`
  - `python_version/orbit_env_v3.py`
  - `python_version/sb4/common/on_policy_algorithm.py`
  - `python_version/sb4/common/buffers.py`
  - `python_version/offline/README.md`
  - `tests/test_v3_port_correctness.py`

## 3. Research Hypothesis

Orbit Wars has long horizons, sparse terminal win/loss reward, reward shaping, V3.1 masked actions, self-play/rule opponents, comet events, and PPO rollouts. Fresh-start PPO spends many samples on openings and may under-sample decisive midgame and endgame states.

Hypothesis:

> A bounded state-start curriculum that over-samples difficult, high-advantage, uncertain, or failure-adjacent states will improve fresh-start evaluation win rate and tactical robustness, without using stale action data.

The first target should be conservative:

- Keep 70-90 percent fresh starts.
- Use 10-30 percent curriculum-loaded starts after warmup.
- Prioritize with rollout advantages first.
- Evaluate only on normal fresh starts for primary success.

## 4. What Transfers From Suarez's Commit

The PufferLib commit proves the useful pattern:

- Add curriculum knobs such as state buffer size, curriculum fraction, warmup state count, and optional annealing.
- Store state starts separately from transition replay.
- Use advantage-derived priority for state sampling.
- Add debug metrics for state-buffer fill, sampled priority distribution, and sampled-vs-population learning signal.

The strongest local transfer is:

```text
priority(state_start_for_env_i) =
    mean(abs(rollout_buffer.advantages[:, i]))
```

Alternative signals should be saved for later experiments:

- Mean absolute GAE advantage.
- Max absolute advantage.
- Value error or win-value uncertainty.
- Terminal proximity.
- Loss/failure flags.
- Invalid-action/no-op pressure.

## 5. What Does Not Transfer Directly

PufferLib's implementation is CUDA-native and stores C environment structs directly. Orbit Wars uses a Rust environment exposed through PyO3, a Python V3 VecEnv wrapper, and a local SB4 PPO fork. The concept transfers, but the implementation points are different.

Orbit Wars also has multi-agent and self-play semantics that a maze state set does not have:

- Learner seat and opponent absolute seats.
- 2-player versus 4-player mode.
- Seat-canonical board spec and ordering.
- Original initial planets, not only current planets.
- Planets, fleets, comets, comet path indices.
- Step count, next fleet id, next planet id.
- Angular velocity.
- Potential-shaping state, especially `phi_prev`.
- Episode seed and future comet determinism.
- Random-opponent RNG state.
- Learner-seat RNG/counter for random learner seats.
- Per-env episode metrics and logging semantics.
- Whether a curriculum-loaded start is a partial episode, a truncated episode, or a separate training segment.

## 6. Existing Local Anchors

The repo already has enough structure to make this plausible:

- Rust env state: `src/env.rs` has `OrbitEnv` with planets, fleets, comets, ids, step count, angular velocity, seeds, opponent RNG, rewards, and `phi_prev`.
- V3 vectorized bindings: `src/lib.rs` exposes `VectorizedOrbitWarsV3`, seated train step paths, debug state get/set, learner-seat mode, and random/rule opponent fast paths.
- Debug restore evidence: `debug_set_state` can restore planets/fleets/comets, step count, angular velocity, ids, and recompute some derived values.
- Existing parity tests: `tests/test_v3_port_correctness.py` already checks debug state roundtrip observation parity with comets.
- V3.1 action/mask path: `python_version/orbit_env_v3.py` applies V3.1 masks from observation target-mask blocks.
- PPO rollout boundary: `python_version/sb4/common/on_policy_algorithm.py::collect_rollouts` owns rollout start/end and calls `compute_returns_and_advantage`.
- Advantage storage: `python_version/sb4/common/buffers.py::RolloutBuffer.advantages` is shaped as `(n_steps, n_envs)` before flattening.
- Offline replay pipeline: `python_version/offline/README.md` already describes Rust/Python replay extraction and verification infrastructure that can later seed a state buffer.

## 7. Non-Negotiables

1. Feature flag first. Default behavior must remain identical when curriculum is disabled.
2. No stale-action replay in PPO. Only start states are replayed; all rollout actions must be sampled by the current policy.
3. Restore parity before training. Snapshot restore must pass observation, mask, reward-shaping, and one-step parity tests before any long run.
4. Fresh-start eval is the primary metric. Curriculum-start performance is diagnostic only.
5. 2p and 4p must be reported separately.
6. V3.1 must remain the primary target path.
7. Curriculum loading must not silently break VecNormalize, terminal observation handling, episode metrics, or opponent pools.
8. All new training knobs must be logged in checkpoint metadata.

## 8. Proposed Architecture

### 8.1 Rust Snapshot API

Add a first-class production snapshot path instead of growing `debug_set_state`.

Suggested Rust data model:

```text
OrbitSnapshot
  schema_version
  num_agents
  planets
  initial_planets
  fleets
  comets
  next_fleet_id
  next_planet_id
  step_count
  angular_velocity
  episode_seed
  next_reset_seed
  phi_prev
  prod_per_planet_initial
  drizzle_phi_coef
  opponent_rng_state
  done
  board_spec
```

Expose vectorized methods on `VectorizedOrbitWarsV3`:

```text
snapshot_states(indices) -> list[OrbitSnapshot-like Python objects]
load_states(indices, snapshots, learner_indices=None, reset_metrics=True) -> dict
```

The returned dict from `load_states` should include:

- `obs`: learner observations after restore.
- `opp_obs` or `opp_obs_v2` when needed.
- `done`: should be false for valid curriculum starts.
- `loaded_indices`: env indices loaded.
- `rejected_indices`: invalid or incompatible snapshots.

Implementation notes:

- Prefer a typed Rust struct internally.
- Python representation can be a dict/list initially for simplicity.
- If RNG serialization is needed, enable a serde-compatible route for `ChaCha8Rng` or store enough deterministic state to resume random opponents exactly.
- Board spec should be captured, restored, and validated. Recomputing only at `step_count == 0` is not enough for production snapshots.
- `phi_prev` should be restored exactly. Recomputing is acceptable only if tests prove byte/float parity for all seats.
- Metrics counters can be reset deliberately on load, but the reset policy must be explicit and logged.

### 8.2 Python State Buffer

Create a Python-side buffer to start. Rust-side storage can come later if Python overhead becomes limiting.

Suggested module:

```text
python_version/state_set_curriculum.py
```

Core types:

```text
StateStartRecord
  snapshot
  priority
  source_step
  source_generation
  num_players
  learner_seat
  step_count
  terminal_distance_bucket
  tags
  stats

StateSetBuffer
  capacity
  min_priority
  alpha
  beta
  fresh_fraction
  warmup_steps
  insert(records)
  sample(k, num_players, rng)
  update_priorities(record_ids, priorities)
  diagnostics()
```

Initial storage policy:

- Bounded ring buffer or reservoir.
- Keep separate 2p and 4p partitions.
- Drop incompatible schema versions.
- Reject terminal/done states.
- Reject states too close to episode cap at first, unless explicitly testing endgame curriculum.
- Store lightweight metadata for prioritization and logging.

Initial priority:

```text
priority = mean(abs(advantages[:, env_idx])) + epsilon
```

Sampling:

```text
P(i) proportional to priority_i ** alpha
```

Start with:

- `alpha = 0.6`
- `epsilon = 1e-6`
- uniform sampling when all priorities are equal
- no importance weights in PPO initially

### 8.3 VecEnv Integration

Extend `RustOrbitWarsVecEnvV3` with curriculum hooks:

```text
enable_state_curriculum(buffer, config)
snapshot_curriculum_starts()
load_curriculum_starts(indices, records)
curriculum_diagnostics()
```

At the start of each rollout:

1. Decide how many envs stay fresh versus curriculum-loaded.
2. Reset all envs normally or only reset fresh envs, depending on the simplest safe path.
3. Load sampled snapshots into selected envs.
4. Refresh learner obs and opponent obs.
5. Mark those envs as episode starts for PPO.

Important PPO semantic:

- `episode_starts` should be true for restored starts, because PPO is beginning a new rollout segment from an externally chosen state.
- The restored segment should not pretend to be a normal full episode for episode-length logging.

### 8.4 PPO Rollout Integration

Modify `OnPolicyAlgorithm.collect_rollouts` conservatively:

1. Before `callback.on_rollout_start()`, ask the env whether it supports curriculum start loading.
2. Capture the exact start snapshot/record id for each env after loading/fresh reset.
3. Collect rollout normally.
4. After `rollout_buffer.compute_returns_and_advantage`, compute per-env priority from `rollout_buffer.advantages[:, env_idx]`.
5. Insert fresh start snapshots into the buffer and update priority for curriculum records.
6. Emit diagnostics through the logger/callback.

Avoid invasive changes to `PPO.train` at first. The buffer can be maintained at rollout boundaries.

### 8.5 Training Script Integration

Add CLI flags to `python_version/train_v3_4.py` and `python_version/train_v3_off_1.py`:

```text
--state-curriculum
--state-buffer-size 50000
--state-curriculum-frac 0.10
--state-curriculum-warmup-steps 1000000
--state-priority-alpha 0.60
--state-priority-signal abs_gae_mean
--state-min-step 20
--state-max-step 198
--state-fresh-eval-only
--state-buffer-save-path ...
--state-buffer-load-path ...
```

Checkpoint metadata must record:

- All curriculum hyperparameters.
- Buffer fill count.
- Snapshot schema version.
- Priority signal.
- Fresh/curriculum fraction schedule.
- Whether offline states were used.

### 8.6 Diagnostics And Logging

Log at every rollout or generation:

- `curriculum/enabled`
- `curriculum/fraction`
- `curriculum/warmup_active`
- `curriculum/buffer_fill`
- `curriculum/buffer_capacity`
- `curriculum/sample_count`
- `curriculum/reject_count`
- `curriculum/priority_mean`
- `curriculum/priority_max`
- `curriculum/priority_entropy`
- `curriculum/sampled_priority_mean`
- `curriculum/sampled_priority_ratio`
- `curriculum/fresh_start_win_rate`
- `curriculum/curriculum_start_win_rate`
- `curriculum/invalid_action_rate_fresh`
- `curriculum/invalid_action_rate_curriculum`
- `curriculum/no_op_rate_fresh`
- `curriculum/no_op_rate_curriculum`
- `curriculum/mean_loaded_step_count`
- `curriculum/2p_buffer_fill`
- `curriculum/4p_buffer_fill`

## 9. Implementation Phases

### Phase 0: Baseline Capture

Goal: establish comparison runs before changing training distribution.

Tasks:

- Record current training defaults from `train_v3_4.py` and `train_v3_off_1.py`.
- Run a short no-curriculum smoke training if compute is available.
- Save fresh-start eval harness commands.
- Record current invalid/no-op/launch metrics.

Exit criteria:

- Baseline command and metrics template documented.
- No code behavior changed.

### Phase 1: Production Snapshot Contract

Goal: reliable snapshot/restore independent of PPO.

Tasks:

- Add Rust `OrbitSnapshot` and nested snapshot structs.
- Expose `snapshot_states` and `load_states`.
- Include board spec, `phi_prev`, seeds, RNG state, and coefficients.
- Return observations after load.
- Add schema/version checks.

Tests:

- Snapshot -> restore -> V3.1 learner obs equality.
- Snapshot -> restore -> V3.1 target mask equality.
- Snapshot -> restore -> one no-op step equality.
- Snapshot -> restore -> reward equality with shaping enabled.
- 2p and 4p coverage.
- Comet-present states.
- Rotating planet states.
- Terminal-near non-terminal states.
- Rust random opponent path.
- Rule opponent path.

Exit criteria:

- Snapshot suite passes before curriculum buffer is implemented.

### Phase 2: State Buffer And Priority Scoring

Goal: store and sample state starts safely.

Tasks:

- Add `python_version/state_set_curriculum.py`.
- Implement bounded buffer with 2p/4p partitions.
- Implement priority insertion and sampling.
- Implement diagnostics.
- Add unit tests for capacity, sampling, partitioning, schema rejection, and reproducible RNG.

Exit criteria:

- Buffer tests pass.
- Sampling distribution is measurable and stable.

### Phase 3: Rollout Boundary Integration

Goal: load state starts into rollout envs without changing PPO updates.

Tasks:

- Add optional curriculum hooks to `RustOrbitWarsVecEnvV3`.
- Integrate with `collect_rollouts`.
- Insert rollout start snapshots after GAE priority is known.
- Treat loaded starts as new episode starts for rollout math.
- Add logging.

Tests:

- Curriculum disabled gives identical behavior to main path for a fixed seed.
- Curriculum enabled with `frac=0` gives identical behavior.
- Curriculum enabled with a tiny synthetic buffer loads exact requested env indices.
- Rollout buffer shapes and episode starts remain valid.
- VecNormalize reward stats do not crash or drift from missing terminal info.

Exit criteria:

- A tiny PPO smoke run completes with curriculum enabled.

### Phase 4: Conservative Live PPO Experiment

Goal: test the idea without destabilizing training.

Initial config:

```text
state_buffer_size = 50_000
state_curriculum_frac = 0.10
state_curriculum_warmup_steps = 1_000_000 to 2_000_000
state_priority_signal = abs_gae_mean
state_priority_alpha = 0.60
fresh_eval_only = true
```

Compare against no-curriculum baseline:

- Same seed where practical.
- Same opponents.
- Same architecture.
- Same total environment steps.
- Same fresh-start eval suite.

Success criteria:

- Fresh-start win rate improves or reaches the same level faster.
- No increase in invalid-action rate.
- No increase in no-op collapse.
- PPO KL, entropy, value loss, and clip fraction remain stable.
- 2p and 4p trends are reported separately.
- Curriculum-start gains do not hide fresh-start regression.

### Phase 5: Offline And Failure-State Seeding

Goal: test whether stored replays and failure states improve sample efficiency.

Only start this after Phase 4 is stable.

State sources:

- Live PPO frontier states from current policy.
- Offline replay states from the existing replay extraction infrastructure.
- Failure/minority states:
  - learner eventually loses
  - high invalid action pressure
  - high no-op rate
  - tactical collapse after comet spawn
  - terminal-near underdog states

Additional tests:

- Offline snapshot schema compatibility.
- Replay-derived state -> Rust observation parity.
- No label leakage from final outcome into action sampling.

### Phase 6: Ablations

Goal: determine which part actually helps.

Ablations:

- Fresh only baseline.
- Uniform state starts.
- Advantage-prioritized state starts.
- Failure-only state starts.
- Endgame-only state starts.
- Midgame-only state starts.
- `frac` sweep: 0.05, 0.10, 0.20, 0.40.
- Warmup sweep.
- Priority alpha sweep.
- 2p-only and 4p-only training.

## 10. Correctness Risks

Highest-risk failure modes:

- `phi_prev` mismatch corrupts potential-based shaping.
- Board spec or canonical ordering mismatch corrupts observations and action slots.
- Missing opponent RNG state changes random-opponent trajectories after restore.
- Incorrect learner seat mapping trains the policy from the wrong viewpoint.
- Loading terminal or invalid states creates broken PPO episode boundaries.
- VecNormalize treats curriculum starts as normal resets and distorts reward stats.
- Episode metrics mix partial curriculum segments with full episodes.
- Overusing state starts improves curriculum-state performance but hurts fresh-start play.
- Buffer over-prioritizes rare pathological states and narrows exploration.

Mitigations:

- Parity tests before PPO.
- Feature flag default off.
- Fresh-start eval as primary metric.
- Conservative curriculum fraction.
- Separate logging for fresh and curriculum segments.
- Separate 2p and 4p buffers.

## 11. Test Plan

Rust/PyO3 tests:

- `tests/test_state_snapshot_contract.py`
- `tests/test_v3_port_correctness.py` additions for snapshot parity
- Existing V3 action/mask tests should continue passing

Python buffer tests:

- `tests/test_state_set_buffer.py`
- Capacity and eviction.
- Priority sampling.
- Schema rejection.
- Partition filtering.
- Deterministic sampling with seed.

Integration tests:

- `tests/test_state_curriculum_vecenv.py`
- Restore selected envs only.
- Refresh observations and opponent observations.
- Loaded starts are marked as episode starts.
- Disabled path is no-op.

Training smoke:

```text
python_version/train_v3_4.py --state-curriculum --state-buffer-size 128 --state-curriculum-frac 0.10 --state-curriculum-warmup-steps 0 --num-envs 8 --n-steps 16 ...
```

Exact smoke command should be finalized after the CLI flags exist.

## 12. Definition Of Done For First Implementation

The first implementation is done only when:

- Snapshot/restore API exists and passes parity tests.
- State buffer exists and is tested.
- PPO can run with curriculum disabled and produces identical behavior to the previous path where deterministic comparison is possible.
- PPO can run with curriculum enabled in a tiny smoke run.
- Training scripts expose curriculum flags.
- Metadata records curriculum config.
- Logs show buffer fill, sample count, priority stats, and fresh/curriculum split.
- A conservative experiment plan is runnable from documented commands.

## 13. Open Questions Before Implementation

1. Should the first curriculum apply to `train_v3_4.py`, `train_v3_off_1.py`, or both in the first pass?
2. Should the first long experiment use only 2p, only mixed 2p/4p, or the current phase schedule?
3. Should curriculum states be persisted across generations/checkpoints immediately, or kept in memory for the first proof?
4. Should random-opponent exact determinism be mandatory in Phase 1, or can the first experiment use rule opponents while RNG serialization is finished?
5. What compute budget is available for the first A/B run?

## 14. Recommended First Go-Ahead Scope

If approved, start with this narrow scope:

1. Build the production snapshot API and parity suite.
2. Build the Python state buffer.
3. Integrate a feature-flagged rollout-start curriculum with `frac=0` default.
4. Run smoke tests only.

Do not start long training from scratch until the snapshot contract is proven.
