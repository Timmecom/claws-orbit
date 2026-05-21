# V2 vs V3 Audit: Rust Physics to Training Pipeline

Audit date: 2026-05-09

Update after action-path fixes: Findings 2, 3, 8, and 9 have been addressed in code. V3 now has a mixed Python/V2-model plus one direct Rust-rule stepping path, sun-crossing V3 launch attempts are invalid and penalized, malformed bucket choices are invalid and penalized, target-mode over-asks are nullified without penalty, and no-op policy outputs canonicalize target/bucket channels to zero. Finding 6 was addressed operationally by allowing direct Rust rules to coexist with bridged V2 rules/models in V3 pools, not by porting every V2 Python rule into Rust.

Scope: compare the current V3 implementation against the V2 system from Rust physics bindings through the Python environment wrapper, opponent bridge, trainer, and tournament/evaluation path. Per request, this intentionally does not audit the V3 observation-space feature breakdown in detail, except where observation handling affects behavior outside the feature schema itself.

Verification performed:

- `cargo check` passes on the current tree.
- `python -m pytest tests/test_v3_port_correctness.py tests/test_train_self_play_aut_config.py -q` is blocked because the installed `orbit_wars_rs` extension is stale relative to the Rust sources. Rebuild is required before Python/Rust integration tests can validate the current source.

Important context: `ISSUES.md` is partially stale. Several old V3 findings have since been fixed in source: V3 invalid penalties are now per-invalid-slot, V3 returns terminal observations separately from reset observations, `TimeLimit.truncated` is no longer always true, `OpponentPoolV3.on_episode_end()` is now called, `VecNormalize` stats are saved/loaded across V3 generations, and `reset_num_timesteps` no longer resets on every V3 generation.

## Executive Summary

V3 has the main architecture in place: a separate Rust V3 pyclass, V3 action compiler, V3 Python VecEnv, V3 policy/action distribution, V2 checkpoint bridge, Rust rule-agent direct stepping path, checkpoint metadata, and generation loop.

The biggest regressions versus V2 are pipeline maturity and comparability, not basic compile failures:

1. The active V3 curriculum is a 4-generation noop-only bootstrap, while V2 has a broad staged curriculum with many rule agents, promoted models, mixed pools, 2p/4p phases, and stronger exposure to pressure.
2. V3 cannot mix direct Rust rule opponents with V2/V3 model opponents in the same pool; V2 can mix rule/model opponents through one Python pool path.
3. V3's direct Rust rule path does not return V2-shaped opponent observations, so it cannot be combined with V2 bridge opponents or Python pools without switching stepping mode.
4. V3 changed V2 trainer/Rust constants as part of this working tree, which weakens "V2 as frozen baseline" comparability.
5. V3 has much less end-to-end evaluation support: the V2 arena recognizes V3 checkpoints only to raise a runtime error, so there is no completed V3 cross-eval/tournament path equivalent to V2.
6. V3 action semantics are more expressive, but the action compiler and policy still have behavioral edges that V2 does not: sun-crossing actions silently no-op without invalid penalty, ship bucket values above the declared range clamp instead of counting invalid, and the no-op action still samples meaningless target/bucket channels.

## Critical / High Findings

### 1. V3's active curriculum is far weaker than V2's current training pipeline

V2 has an extensive staged curriculum in `python_version/train_self_play_aut.py`, with many hand-authored rule opponents, mixed-opponent phases, promoted checkpoints, 2p/4p transitions, random learner seats, and per-phase hyperparameters.

Evidence:

- V2 early curriculum includes broad rule diversity and random 4p seats in `python_version/train_self_play_aut.py:62`.
- V2 later active phases use self-pool style specs with promoted models and rule agents in `python_version/train_self_play_aut.py:329`.
- V3 active `PHASES` has only `"Phase 1 - Noop"`, `gen_count: 4`, `opponents: ["noop"]`, and `num_players: 4` in `python_version/train_v3.py:82`.
- The V3 Rust-rule, V2-promoted, and self-pool phases are present only as commented-out scaffolding in `python_version/train_v3.py:96`.

Why V2 is superior here:

V2 already forces the learner to deal with multiple rule archetypes, promoted checkpoints, and 2p/4p mode changes. V3's default run mainly trains expansion mechanics against non-acting opponents. That is a large regression in strategic pressure before staging.

Recommended fix:

Promote a real V3 curriculum before staging. At minimum, activate separate phases for Rust rules, V2 bridge opponents, V2 rule bridges, and V3 self-play. If the noop-only phase is intentionally a smoke harness, rename it and add a production V3 trainer entrypoint.

### 2. V3 cannot mix direct Rust rule opponents with model opponents in one opponent pool

V2's opponent pipeline uses one Python opponent function/pool abstraction. That lets it mix rule agents, best checkpoints, promoted checkpoints, latest checkpoints, and recent checkpoints in the same phase.

V3's `resolve_gen_opponent()` refuses a self-pool that contains both Rust rules and Python/model entries.

Evidence:

- `python_version/train_v3.py:361` reads `rust_rules`.
- `python_version/train_v3.py:363` raises `ValueError` when Rust rule entries coexist with other entries.
- `python_version/train_v3.py:368` only supports a direct Rust rule phase when exactly one Rust rule is present.
- The direct Rust stepping method `step_compile_train_seated_with_rule_opponents()` takes one `agent_name` for all opponent seats in `src/lib.rs:2898`.

Why V2 is superior here:

V2 can sample a mixed adversary population per episode. V3 must split Rust rules and model opponents into separate phases, which reduces within-generation diversity and makes phase config easier to misunderstand.

Recommended fix:

Either add a mixed V3 stepping path that can apply Rust rules to selected seats and model actions to other seats, or enforce separate phase definitions in the config with clear names and no commented mixed examples.

### 3. V3 Rust-rule direct stepping is all-or-nothing and less flexible than V2's opponent path

The V3 Rust-rule path is fast and valuable, but it bypasses the normal Python opponent observation/action path entirely. It accepts only learner actions plus one Rust rule agent name.

Evidence:

- `python_version/orbit_env_v3.py:242` chooses the direct Rust-rule method when `opponent_fn` is a `RustRuleOpponent`.
- `src/lib.rs:2898` exposes `step_compile_train_seated_with_rule_opponents(learner_actions, learner_indices, agent_name, reset_learner_indices)`.
- In that method, every non-learner seat calls the same `rule_agent.act(...)` in `src/lib.rs:3006`.
- This path returns V3 `opp_obs` but does not return `opp_obs_v2` in `src/lib.rs:3117`.

Why V2 is superior here:

V2 has one general Python-side opponent pathway. The same environment wrapper can handle random, noop, Python rule functions, checkpoint models, and opponent pools. V3 has a faster direct path, but it fragments the pipeline and cannot compose rule and model opponents.

Recommended fix:

Keep the fast Rust-rule path, but add a composable path for mixed seats. A practical shape is: Rust fills action buffers for Rust-rule seats, Python supplies model actions for model seats, then the same Rust `env.step()` call executes all actions.

### 4. V2 has been modified while V3 is supposed to coexist with it

`SPACES-V3.md` says V2 code is never modified and V3 checkpoints load with V3-specific policy classes while V2 remains the original baseline. The working tree does modify V2 behavior and V2 trainer hyperparameters.

Evidence:

- `src/env.rs` changes V2 `SHAPING_GAMMA` from `0.995` to `0.9975` and updates comments around V2 shaping constants.
- `python_version/train_self_play_aut.py`, `python_version/train_self_play_aut_updated.py`, and `python_version/train_self_play_a100.py` change PPO/VecNormalize `gamma` from `0.995` to `0.9975`.
- `tests/test_v3_port_correctness.py:101` now asserts the changed V2 gamma, so the test suite treats this drift as expected.

Why V2 is superior here:

V2 checkpoints and tournament history were produced under a known contract. Changing the baseline while adding V3 makes regression diagnosis harder: a V2-vs-V3 difference may be from V3, or from a changed V2 trainer/environment.

Recommended fix:

Decide explicitly. If V2 must remain a frozen baseline, revert V2 gamma/trainer changes and keep gamma changes V3-only. If the new gamma is intentional for future V2 runs, update `SPACES-V3.md` and docs so "V2 read-only" is no longer stated.

### 5. V3 has no completed tournament/cross-evaluation path comparable to V2

V2 has a working arena/packager path around learned checkpoints and submissions. V3 is only detected as a distinct competitor kind, then rejected at runtime.

Evidence:

- `test_agents_v2/arena_core.py:546` detects V3 checkpoint paths by suffix/path.
- `test_agents_v2/arena_core.py:551` returns an agent that raises `RuntimeError`.
- The error says V3 checkpoints cannot act directly from the legacy pure-Python arena observation in `test_agents_v2/arena_core.py:553`.

Why V2 is superior here:

Before staging, V2 has an operational tournament path. V3 training may produce checkpoints, but there is no equivalent automated cross-eval route to compare V3 checkpoints against V2 checkpoints/rules in the same reliable way.

Recommended fix:

Add a Rust V3 evaluation harness or a V3-to-V2 adapter tournament path before relying on V3 checkpoint quality. The current placeholder should stay loud, but it means V3 is not evaluation-complete.

### 6. V3's active Rust rule roster is much smaller than V2's rule opponent roster

V2 exposes about 29 Python rule opponents through `RULE_BASED_OPPONENTS`, including "terrible" probes, expansion openers, anti-rushers, center/edge strategies, and pressure balancers.

V3 direct Rust rules expose only five names.

Evidence:

- V2 rule dictionaries are built in `python_version/orbit_env.py:2228` through `python_version/orbit_env.py:2267`.
- Rust V3 direct rule names are `bleed_basic`, `bleed_mid`, `bleed_advanced`/`bleed_03h`, `pressure`, and `greedy_expand` in `src/rule_agents/mod.rs:11`.
- V3 can bridge V2 Python rules through `V2AsV3Opponent`, but those run through the Python/V2-observation path, not the fast direct Rust-rule path.

Why V2 is superior here:

V2's rule diversity is broader and already integrated into training phases. V3's fast direct rule path has fewer tactical archetypes, while its V2-rule bridge cannot be mixed with direct Rust rules in one pool.

Recommended fix:

Either port more V2 rule archetypes to Rust or make bridged V2 rules first-class in the production V3 curriculum. Do not rely on the five Rust rule names as a full substitute for V2's opponent diversity.

## Medium Findings

### 7. V3 default shaping scale is much larger than V2 and lacks the V2 updated trainer's beta scheduling

V2's Rust shaping scale is `0.002`. V3's Rust shaping scale is `0.2`, a 100x larger default. That may be intentional for V3, but the current V3 trainer does not expose/apply a per-phase shaping beta like `train_self_play_aut_updated.py`.

Evidence:

- V2 `SHAPING_SCALE = 0.002` in `src/env.rs:142`.
- V3 `V3_SHAPING_SCALE = 0.2` in `src/env_v3.rs:40`.
- V3 env exposes `set_shaping_scale()` in `src/lib.rs:2192`.
- `train_self_play_aut_updated.py` has `DEFAULT_BETA`, `apply_phase_beta()`, and applies beta before rollouts in `python_version/train_self_play_aut_updated.py:98` and `python_version/train_self_play_aut_updated.py:1232`.
- `python_version/train_v3.py` does not define or apply `beta`.

Why V2 is superior here:

The updated V2 trainer can tune dense reward strength by phase. V3 is locked to the Rust default unless manually changed outside the trainer, making reward shaping less controlled during curriculum transitions.

Recommended fix:

Add a `beta` field to V3 phase schedules and call `set_shaping_scale()` through the VecEnv wrapper, mirroring the V2 updated trainer.

### 8. V3 target/source ship semantics are more expressive but not fully validated

V3 adds target-mode and source-mode launch semantics, which is a real upgrade. Some edge cases are less strict than the declared discrete space.

Evidence:

- Launch modes above 2 are now counted invalid in `src/env_v3.rs:1308`.
- Target indices outside `0..88` are counted invalid in `src/env_v3.rs:1322`.
- Bucket values are still clamped with `.min(V3_SHIP_BUCKETS - 1)` in `src/env_v3.rs:1336`, so malformed bucket `5+` becomes bucket 4 instead of invalid.
- Routes crossing the sun are skipped with `continue` in `src/env_v3.rs:1351` but are not counted invalid.

Why V2 is superior here:

V2's action contract is simpler and more battle-tested. V3 introduces richer semantics, but malformed/debug actions and sun-blocked actions can silently become no-ops. That makes invalid-action metrics undercount some policy or adapter problems.

Recommended fix:

Count out-of-range buckets as invalid. Decide whether sun-blocked launches should be "masked legal but no-op" or "invalid and penalized"; then align compiler, masks, and tests.

### 9. V3 action distribution still samples target/bucket channels for no-op slots

V3 improved `log_prob()` and entropy so target/bucket channels only contribute when launch mode is active. However, `sample()` and `mode()` still emit target and bucket choices for every no-op source.

Evidence:

- `log_prob()` multiplies target and bucket log-probs by `active_launch` in `python_version/orbit_env_v3.py:118`.
- `entropy()` weights target/bucket entropy by non-noop launch probability in `python_version/orbit_env_v3.py:128`.
- `sample()` always samples launch, target, and pct distributions in `python_version/orbit_env_v3.py:135`.
- `mode()` always argmaxes launch, target, and pct distributions in `python_version/orbit_env_v3.py:141`.

Why V2 is superior here:

V2 also has a factored action row, but it only has launch/noop plus target/bucket. V3 has three launch modes and two meaningfully different bucket interpretations, so meaningless target/bucket emissions are more likely to confuse debugging, adapter behavior, and metrics.

Recommended fix:

Canonicalize sampled/mode actions after launch selection: when launch is 0, force target and bucket to 0. This does not change executed behavior but makes logs, replay inspection, and adapter outputs cleaner.

### 10. V3 rule-agent lookup can panic from Python-facing paths

`get_rule_agent()` panics on an unknown Rust rule name.

Evidence:

- `src/rule_agents/mod.rs:20` uses `panic!("unknown rule agent: {other}")`.
- `python_version/orbit_env_v3.py:239` accepts any string starting with `rust_rule:`.
- The Python wrapper does not validate the rule name before passing it into Rust.

Why V2 is superior here:

V2 Python opponent resolution raises Python `ValueError` for unknown opponent specs. A Rust panic from a Python-facing call is rougher operationally and can be harder to recover from in training jobs.

Recommended fix:

Make `get_rule_agent()` return `Result<Box<dyn RuleAgent>, PyErr>` or validate names in Python against an exported list before calling the Rust direct path.

### 11. V3 metadata does not yet encode enough compatibility information for future loading/eval

V3 writes metadata, but the production ecosystem around it is thinner than V2's packager/tournament expectations.

Evidence:

- V3 checkpoint metadata includes run/generation/phase/opponent/mode/player/timesteps fields in `python_version/train_v3.py:403`.
- The V2 arena requires metadata such as `recommended_policy_mode` and `num_players` for learned specs in `test_agents_v2/arena_core.py:235` and `test_agents_v2/arena_core.py:274`.
- V3 arena support is currently a placeholder that raises before using any policy adapter in `test_agents_v2/arena_core.py:551`.

Why V2 is superior here:

V2 checkpoints can move into packaging and tournament tools. V3 checkpoint metadata is useful for training history but not yet enough to power the same evaluation/deployment flow.

Recommended fix:

Standardize V3 metadata fields needed for evaluation: obs/action version, policy class, player count, recommended deterministic/stochastic mode, bridge compatibility, and VecNormalize dependency.

### 12. V3 Python tests are currently blocked by a stale native extension

This is not a source-code logic bug, but it matters before staging.

Observed command:

```powershell
python -m pytest tests/test_v3_port_correctness.py tests/test_train_self_play_aut_config.py -q
```

Failure:

```text
RuntimeError: orbit_wars_rs is stale: the installed native extension is older than the Rust sources.
Installed binary: C:\Users\Emmanuel Oluyoyin\AppData\Local\Packages\PythonSoftwareFoundation.Python.3.13_qbz5n2kfra8p0\LocalCache\local-packages\Python313\site-packages\orbit_wars_rs\orbit_wars_rs.cp313-win_amd64.pyd
Rebuild it with `cargo check` and `maturin develop --release` from the repository root.
```

Why V2 is superior here:

V2 has existing tested behavior and a historically built extension. V3's new Rust/Python boundary cannot be validated in this workspace until the extension is rebuilt.

Recommended fix:

Run `maturin develop --release`, then rerun at least:

```powershell
python -m pytest tests/test_v3_port_correctness.py tests/test_train_self_play_aut_config.py -q
```

## Lower-Priority Differences / Caveats

### 13. V3 direct `step_compile()` is less complete than `step_compile_train_seated()`

The V3 training path returns terminal/truncated metadata and true terminal observations. The simpler V3 `step_compile()` path does not return `truncated` or `terminal_obs`.

Evidence:

- `step_compile()` returns `obs`, `opp_obs`, `reward`, `done`, `terminated`, and `is_success` in `src/lib.rs:2363`.
- `step_compile_train_seated()` returns `truncated`, `terminal_obs`, and `learner_metrics` in `src/lib.rs:2859`.

Impact:

If any tests, debug loops, or future wrappers use `step_compile()` instead of the seated training path, they get a less SB3-complete API.

Recommended fix:

Either mark `step_compile()` as debug-only or align its return contract with `step_compile_train_seated()`.

### 14. V3 keeps `log_std_init` fields even though the action policy is categorical

V2's trainer/policy uses `log_std` controls. V3's action distribution is categorical, so `log_std_init` is accepted but ignored in the policy.

Evidence:

- V3 phase config includes `log_std_init` in `python_version/train_v3.py:90`.
- `OrbitWarsTransformerPolicyV3` accepts `log_std_init`, `log_std_min`, and `log_std_max` but discards them with `_ = (...)` in `python_version/orbit_env_v3.py:463`.
- There is no V3 `apply_std_override()` equivalent in `python_version/train_v3.py`.

Why V2 is superior here:

V2's exploration knobs map to its policy implementation. V3's retained knob is inert and can mislead future tuning.

Recommended fix:

Remove `log_std_init` from V3 phases or replace it with categorical exploration controls, such as entropy coefficient schedules or launch-mode priors.

### 15. V3 path conventions differ from documentation and V2-era directories

V3 defaults to `rl/checkpoints/v3`, while docs/spec examples reference `checkpoints/v3` and existing V2 promoted models live under `rl/checkpoints/training_stage_1`.

Evidence:

- `python_version/train_v3.py:445` defaults `--save-dir` to `rl/checkpoints/v3`.
- V3's V2 bridge seed list points to `rl/checkpoints/training_stage_1/...` in `python_version/train_v3.py:75`.
- `SPACES-V3.md` describes `checkpoints/v2` and `checkpoints/v3`.

Impact:

Not a runtime regression, but tooling and human expectations can drift. This matters before staging if downstream scripts assume one layout.

Recommended fix:

Pick one path convention and update docs, metadata, packager, and training defaults consistently.

## Things Checked That Are Not Current Findings

These were listed or implied in earlier notes, but the current tree appears to have addressed them:

- V3 invalid penalty count: fixed. `src/lib.rs:2772` and `src/lib.rs:3070` multiply by `learner_invalid`, and `tests/test_v3_port_correctness.py:111` covers invalid launch modes.
- V3 launch mode validation: fixed for modes `>2` in `src/env_v3.rs:1308`.
- V3 terminal observations under auto-reset: fixed for `step_compile_train_seated()` and the Python wrapper. Rust writes `terminal_obs` before reset in `src/lib.rs:2734`, and Python uses it in `python_version/orbit_env_v3.py:307`.
- V3 `TimeLimit.truncated`: fixed for the Python wrapper. It uses returned `truncated` instead of setting it unconditionally in `python_version/orbit_env_v3.py:314`.
- V3 V2-opponent reset-seat stale observation: appears fixed. Rust builds `effective_learners` using reset seats only for done rows in `src/lib.rs:2819`.
- V3 `OpponentPoolV3` rotation: fixed. The wrapper calls `on_episode_end(dones)` in `python_version/orbit_env_v3.py:292`.
- V3 `VecNormalize` persistence: fixed. `train_v3.py` loads the prior generation stats in `python_version/train_v3.py:525` and saves current stats in `python_version/train_v3.py:605`.
- V3 PPO timestep continuity: fixed. `reset_num_timesteps` is now conditional in `python_version/train_v3.py:600`.
- V3 comet exposure in normal planet blocks: appears fixed. `copy_planet_block_v3()` skips comet planets in `src/env_v3.rs:1385`, and `tests/test_v3_port_correctness.py:243` covers it.
- V3 checkpoint custom-object loading: improved. `SB3OpponentV3` and `V2AsV3Opponent` both use `_load_custom_objects()` in `python_version/orbit_env_v3.py:541` and `python_version/orbit_env_v3.py:593`.

## Suggested Pre-Stage Checklist

1. Rebuild the native extension with `maturin develop --release`.
2. Run `python -m pytest tests/test_v3_port_correctness.py tests/test_train_self_play_aut_config.py -q`.
3. Decide whether V2 gamma/trainer changes are intentional or should be reverted to preserve V2 as a frozen baseline.
4. Replace the noop-only active V3 schedule with a production curriculum or clearly separate smoke and production trainer files.
5. Add a V3 evaluation path that can run V3 checkpoints against V2 checkpoints/rules without the placeholder runtime error.
6. Decide how to handle Rust-rule/model mixing in V3 opponent pools.
7. Add tests for V3 bucket out-of-range behavior, sun-crossing invalid/no-op semantics, Rust rule unknown-name handling, and the production V3 curriculum schedule.
