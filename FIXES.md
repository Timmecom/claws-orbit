# Fixes

This file tracks the discrepancy items from [PLAN.md](/C:/Builds/hackathon/claws-orbit/PLAN.md), what was changed, and what test coverage now guards each item.

## A. Game Rules

### A1. Comet RNG seeding diverged
- Fix implemented:
  [src/env.rs](/C:/Builds/hackathon/claws-orbit/src/env.rs) now mirrors Python's `random.Random(f"orbit_wars-comet-{episode_seed}-{spawn_step}")` state instead of using the custom `ChaCha8Rng` mixer. A Python-compatible Mersenne Twister reader was added and [src/gen.rs](/C:/Builds/hackathon/claws-orbit/src/gen.rs) now accepts a generic comet RNG. [src/lib.rs](/C:/Builds/hackathon/claws-orbit/src/lib.rs) exposes `debug_episode_seed` so parity tests can compare the exact same episode.
- Coverage:
  [tests/test_comet_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_comet_parity.py), [tests/test_dynamics.py](/C:/Builds/hackathon/claws-orbit/tests/test_dynamics.py)

### A1b. Initial episode seed parity was still incomplete
- Fix implemented:
  [src/env.rs](/C:/Builds/hackathon/claws-orbit/src/env.rs) no longer samples a fresh internal episode seed on reset for parity-facing envs. The public seed is now the actual episode seed used for angular velocity, planet generation, and home-group assignment. [src/gen.rs](/C:/Builds/hackathon/claws-orbit/src/gen.rs) now accepts a Python-compatible init RNG so the Rust opening board matches `python_version/orbit_wars.py` for the same seed.
- Coverage:
  [tests/test_episode_seed_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_episode_seed_parity.py)

### A2. Fleet speed lower bound
- Fix implemented:
  No behavior change was required because the legal launch domain already guarantees `ships >= 1`, so the Rust lower clamp is a defensive no-op. I added parity comments in [src/env.rs](/C:/Builds/hackathon/claws-orbit/src/env.rs) and [submissions/_main_template.py](/C:/Builds/hackathon/claws-orbit/submissions/_main_template.py), plus an exact parity test.
- Coverage:
  [tests/test_speed_formula_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_speed_formula_parity.py)

### A3. Comet spawn step timing
- Fix implemented:
  No separate code change was needed after A1; spawn timing is now verified against the Python interpreter on the first spawn boundary.
- Coverage:
  [tests/test_comet_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_comet_parity.py)

### A4. Comet path resampling algorithm
- Fix implemented:
  No resampling rewrite was needed. Once the RNG stream matched Python, the generated paths matched the reference exactly, so the existing algorithm was retained.
- Coverage:
  [tests/test_comet_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_comet_parity.py)

### A5. Terminal reward dtype int vs float
- Fix implemented:
  No code change. Rewards remain numeric-compatible floats in Rust.
- Coverage:
  [tests/test_reward_terminal_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_reward_terminal_parity.py)

### A6. Configuration scrubbing fallback
- Fix implemented:
  No code change. This is a Python interpreter/Kaggle contract, not a Rust env behavior.
- Coverage:
  [tests/test_upstream_regression.py](/C:/Builds/hackathon/claws-orbit/tests/test_upstream_regression.py)

## B. Observation and Action Schema

### B1. Observation contract mismatch
- Fix implemented:
  Added explicit documentation in [python_version/orbit_env.py](/C:/Builds/hackathon/claws-orbit/python_version/orbit_env.py) that the Rust env uses a packed tensor and that Kaggle-style consumers must go through the adapter or packaged builder. The adapter in [test_agents_v1/kaggle_script_adapter.py](/C:/Builds/hackathon/claws-orbit/test_agents_v1/kaggle_script_adapter.py) now carries the canonical keys plus the local `step` helper, and no longer invents `turn`.
- Coverage:
  [tests/test_kaggle_obs_schema_keys.py](/C:/Builds/hackathon/claws-orbit/tests/test_kaggle_obs_schema_keys.py), [tests/test_submission_obs_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_submission_obs_parity.py), [tests/test_kaggle_adapter_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_kaggle_adapter_parity.py)

### B1b. Comet canonical slot ordering and first-placement obs symmetry
- Fix implemented:
  [src/env.rs](/C:/Builds/hackathon/claws-orbit/src/env.rs), [submissions/_main_template.py](/C:/Builds/hackathon/claws-orbit/submissions/_main_template.py), and [test_agents_v1/kaggle_script_adapter.py](/C:/Builds/hackathon/claws-orbit/test_agents_v1/kaggle_script_adapter.py) now sort comet slots by effective initial path coordinates instead of the raw `-99, -99` placeholder, and first-placement comet velocity features are treated as `0, 0` instead of an off-board jump from the sentinel position. I also made the centroid-boundary `inside` flag tolerant to floating tie noise so mirrored seats do not diverge on boundary-equality cases.
- Coverage:
  [tests/test_watch_seed_symmetry.py](/C:/Builds/hackathon/claws-orbit/tests/test_watch_seed_symmetry.py), [tests/test_submission_rollout_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_submission_rollout_parity.py), [tests/test_submission_obs_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_submission_obs_parity.py)

### B2. Packaged action contract must return Kaggle move lists
- Fix implemented:
  [submissions/package.py](/C:/Builds/hackathon/claws-orbit/submissions/package.py) now performs a fresh-subprocess runtime verification that imports the built tarball and calls `agent()` with a synthetic Kaggle observation, failing the build if the return type is not `list[list[3]]`. Separately, [submissions/_main_template.py](/C:/Builds/hackathon/claws-orbit/submissions/_main_template.py) now uses the same intercept solve, target prediction, and sun-crossing rejection logic as the Rust native compiler instead of the earlier heuristic lead-angle approximation.
- Coverage:
  [tests/test_submission_packaging_smoke.py](/C:/Builds/hackathon/claws-orbit/tests/test_submission_packaging_smoke.py), [tests/test_submission_isolation.py](/C:/Builds/hackathon/claws-orbit/tests/test_submission_isolation.py), [tests/test_submission_action_parity_2p.py](/C:/Builds/hackathon/claws-orbit/tests/test_submission_action_parity_2p.py), [tests/test_submission_action_parity_4p.py](/C:/Builds/hackathon/claws-orbit/tests/test_submission_action_parity_4p.py), [tests/test_submission_rollout_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_submission_rollout_parity.py)

### B3. `remainingOverageTime` default
- Fix implemented:
  No code change was needed because [submissions/smoke_test.py](/C:/Builds/hackathon/claws-orbit/submissions/smoke_test.py) was already at `60.0`; I added a regression test.
- Coverage:
  [tests/test_smoke_default_timeout.py](/C:/Builds/hackathon/claws-orbit/tests/test_smoke_default_timeout.py)

## C. Training Pipeline

### C1. Training env identity differs from Kaggle interpreter
- Fix implemented:
  The biggest sources of training/live drift were split across A1 and A1b: comet RNG parity and opening-board seed parity. Both are now fixed, and I added live-progression parity checks so the Rust env, adapter, and packaged submission are compared against Kaggle/Python paths through actual rollout steps.
- Coverage:
  [tests/test_comet_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_comet_parity.py), [tests/test_dynamics.py](/C:/Builds/hackathon/claws-orbit/tests/test_dynamics.py), [tests/test_episode_seed_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_episode_seed_parity.py), [tests/test_submission_obs_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_submission_obs_parity.py), [tests/test_submission_rollout_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_submission_rollout_parity.py), [tests/test_arena_vs_kaggle_score_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_arena_vs_kaggle_score_parity.py)

### C2. Training config test was sparse
- Fix implemented:
  Extended [tests/test_train_self_play_aut_config.py](/C:/Builds/hackathon/claws-orbit/tests/test_train_self_play_aut_config.py) with a CLI/metadata default snapshot so recipe-surface drift is pinned.
- Coverage:
  [tests/test_train_self_play_aut_config.py](/C:/Builds/hackathon/claws-orbit/tests/test_train_self_play_aut_config.py)

## D. Evaluation / Watch

### D1. Local arena uses Rust env directly
- Fix implemented:
  The underlying engine drift was addressed via A1 and A1b, and the remaining seed-1/2 watch asymmetry was fixed in the observation path and comet first-placement handling. I also added an end-to-end smoke that compares native-arena completion/reward shape with the Kaggle interpreter for the same resolved episode seed.
- Coverage:
  [tests/test_arena_vs_kaggle_score_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_arena_vs_kaggle_score_parity.py), [tests/test_kaggle_adapter_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_kaggle_adapter_parity.py), [tests/test_watch_seed_symmetry.py](/C:/Builds/hackathon/claws-orbit/tests/test_watch_seed_symmetry.py)

### D2. Replay format
- Fix implemented:
  No code change. This remains a local-viewer artifact rather than a Kaggle replay contract bug.
- Coverage:
  Covered indirectly by existing arena/replay tests; no new behavior change was needed.

## E. Packaging / Submission

### E1. No automated post-build tarball verification
- Fix implemented:
  Added `_verify_packaged_agent_runtime()` in [submissions/package.py](/C:/Builds/hackathon/claws-orbit/submissions/package.py) and exercised it in tests.
- Coverage:
  [tests/test_submission_packaging_smoke.py](/C:/Builds/hackathon/claws-orbit/tests/test_submission_packaging_smoke.py), [tests/test_submission_isolation.py](/C:/Builds/hackathon/claws-orbit/tests/test_submission_isolation.py)

### E2. Bundled `envs/orbit_env.py` strip risk
- Fix implemented:
  The new runtime verification catches import/load regressions from over- or under-stripping in a clean subprocess.
- Coverage:
  [tests/test_submission_packaging_smoke.py](/C:/Builds/hackathon/claws-orbit/tests/test_submission_packaging_smoke.py), [tests/test_submission_isolation.py](/C:/Builds/hackathon/claws-orbit/tests/test_submission_isolation.py)

### E3. 2p vs 4p inference at submission time
- Fix implemented:
  No template rewrite was needed because the packaged path already inferred seat/player structure correctly. I added explicit 2p and 4p smoke coverage.
- Coverage:
  [tests/test_submission_2p_4p_runs.py](/C:/Builds/hackathon/claws-orbit/tests/test_submission_2p_4p_runs.py), [tests/test_submission_action_parity_2p.py](/C:/Builds/hackathon/claws-orbit/tests/test_submission_action_parity_2p.py), [tests/test_submission_action_parity_4p.py](/C:/Builds/hackathon/claws-orbit/tests/test_submission_action_parity_4p.py)

## F. Reference Test Coverage Gaps

### F1. `test_seed_hidden_from_agents_but_in_replay`
- Fix implemented:
  No code change. Existing Python-side upstream regression already covered this.
- Coverage:
  [tests/test_upstream_regression.py](/C:/Builds/hackathon/claws-orbit/tests/test_upstream_regression.py)

### F2. `test_seed_hidden_when_unset_by_user`
- Fix implemented:
  No code change. Existing Python-side upstream regression already covered this.
- Coverage:
  [tests/test_upstream_regression.py](/C:/Builds/hackathon/claws-orbit/tests/test_upstream_regression.py)

### F3. `test_reward_tie_at_max_steps`
- Fix implemented:
  Added native Rust parity coverage.
- Coverage:
  [tests/test_reward_terminal_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_reward_terminal_parity.py)

### F4. `test_reward_all_eliminated`
- Fix implemented:
  Added native Rust parity coverage.
- Coverage:
  [tests/test_reward_terminal_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_reward_terminal_parity.py)

### F5. `test_reward_4_player_elimination`
- Fix implemented:
  Added native Rust parity coverage.
- Coverage:
  [tests/test_reward_terminal_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_reward_terminal_parity.py)

### F6. `test_reward_includes_fleet_ships`
- Fix implemented:
  Added native Rust parity coverage.
- Coverage:
  [tests/test_reward_terminal_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_reward_terminal_parity.py)

### F7. `test_rewards_set_at_max_steps`
- Fix implemented:
  Covered by the same native terminal reward parity work.
- Coverage:
  [tests/test_reward_terminal_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_reward_terminal_parity.py)

### F8. `test_fast_fleet_hits_planet_before_sun`
- Fix implemented:
  Added native Rust parity coverage.
- Coverage:
  [tests/test_reward_terminal_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_reward_terminal_parity.py)

### F9. `test_combat_resolution_user_example`
- Fix implemented:
  No code change was needed; existing upstream/native dynamics coverage already exercises combat equivalence.
- Coverage:
  [tests/test_upstream_regression.py](/C:/Builds/hackathon/claws-orbit/tests/test_upstream_regression.py), [tests/test_dynamics.py](/C:/Builds/hackathon/claws-orbit/tests/test_dynamics.py)

### F10. `test_scrubbed_config_passes_remote_agent_make`
- Fix implemented:
  No code change. Existing regression coverage already pinned the JSON schema contract.
- Coverage:
  [tests/test_upstream_regression.py](/C:/Builds/hackathon/claws-orbit/tests/test_upstream_regression.py)

## Additional Stabilization

- [tests/test_submission_2p_4p_runs.py](/C:/Builds/hackathon/claws-orbit/tests/test_submission_2p_4p_runs.py) and [tests/test_submission_packaging_smoke.py](/C:/Builds/hackathon/claws-orbit/tests/test_submission_packaging_smoke.py) now build their synthetic checkpoints through the real attention-based target head path by biasing side embeddings plus `q_proj`/`k_proj`, which makes the 4-player smoke stable under the full suite instead of occasionally emitting zero launches.
- [pytest.ini](/C:/Builds/hackathon/claws-orbit/pytest.ini) filters the unrelated `PydanticDeprecatedSince20` warnings emitted by the vendored `kaggle_environments` `werewolf` package. Those warnings were external noise and not Orbit Wars failures.

## K. Post-Validation Follow-Ups

### K1. Constructor deadlock from Python reset work
- Fix implemented:
  Already fixed earlier in [src/lib.rs](/C:/Builds/hackathon/claws-orbit/src/lib.rs) by releasing the GIL around parallel env construction. No further change was needed in this pass.
- Coverage:
  Covered indirectly by the full Rust-env reset/step suites that would otherwise hang.

### K2. Reset throughput regression from Python-in-reset initialization
- Fix implemented:
  [src/env.rs](/C:/Builds/hackathon/claws-orbit/src/env.rs) no longer imports Python or calls `orbit_wars.generate_planets()` during every reset. `PyRandomRng::from_seed_u64()` now seeds the MT19937 state natively using CPython-compatible `init_by_array` semantics, and reset-time angular velocity, initial planet generation, and home-group selection all run in Rust while preserving Python/Kaggle parity.
- Coverage:
  [tests/test_episode_seed_parity.py](/C:/Builds/hackathon/claws-orbit/tests/test_episode_seed_parity.py), [tests/test_reset_throughput.py](/C:/Builds/hackathon/claws-orbit/tests/test_reset_throughput.py)

### K3. Neighboring envs overlapped on sequential reset seeds
- Fix implemented:
  [src/env.rs](/C:/Builds/hackathon/claws-orbit/src/env.rs) now advances `next_reset_seed` with the planned 64-bit LCG step instead of `+1`. The public first-episode seed contract stays the same; only later resets change, to improve long-run training diversity.
- Coverage:
  [tests/test_reset_seed_progression.py](/C:/Builds/hackathon/claws-orbit/tests/test_reset_seed_progression.py)
