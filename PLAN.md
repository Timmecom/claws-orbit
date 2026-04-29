# Plan: Profile + Optimize Orbit Wars PPO Training Speed

## Context

Both the bench harness and the training script have regressed by roughly **~8×** on this branch:

| Path | Before | Now | Slowdown |
|---|---|---|---|
| `bench_wrapper.py` (steps/sec) | **250k+** | **~30k** | ~8.3× |
| `train_self_play_aut.py` (steps/sec) | **~14k** | **~1.7k** | ~8.2× |

The wrapper-vs-training ratio (~18×) is unchanged — that gap is the cost of PPO/policy/buffer/GPU and was already there. What's *new* is an ~8× regression that hits **both** runs equally, which means the regression must live in code that's common to both: **the Rust env step + the numpy-side handling of its outputs**. The PPO/transformer/buffer hot path is *not* the regression — it was always the 18× tax.

What changed on this branch:

- **OBS_DIM 2420 → 2929** (+21%) — `MAX_PLANETS 40→44`, `PLANET_FEATS 30→33`, `GLOBAL_FEATS 20→25`.
- **ACTION_DIM 120 → 132** (+10%); **TARGET_INDEX_DIM 80 → 88**.
- New seat-canonical planet ordering in Rust (`src/env.rs` ~200–325) — extra per-step affine transform + sort/partition per env per agent.
- New `target_mask` emitted from Rust on top of `source_mask` (extra per-env-per-agent fill).
- Reward shaping moved entirely into Rust (potential Φ + invalid penalty + clip).
- Transformer was **shrunk** in params (so the policy itself isn't the new cost).

A 21% obs growth and a +10% mask doesn't account for an 8× cliff on its own. The most likely true culprits are: the new **seat-canonical transform** running per env per agent inside the Rayon parallel section (4× the work for 4 players), the **new target_mask write**, and possibly **lost Rayon parallelism** if the new code holds a borrow / does a sequential pass that wasn't there before. We have to measure to find out.

GPU is in use elsewhere — **we cannot run training**. All profiling/optimization happens via [bench_wrapper.py](python_version/bench_wrapper.py) plus new CPU stress tests, focusing on the Rust env and its Python boundary. We measure component-level timings rather than end-to-end training fps.

Goal: profile every per-step component, fix the hottest paths, and document each `% gain` in [OPTIMIZING.md](OPTIMIZING.md) at the repo root.

---

## Hot-Path Map (verified during exploration)

Per-step Python work in `OnPolicyAlgorithm.collect_rollouts` ([sb4/common/on_policy_algorithm.py:194-256](python_version/sb4/common/on_policy_algorithm.py:194)):

1. `obs_as_tensor(self._last_obs, self.device)` — `torch.from_numpy + .to(device)`
2. `self.policy(obs_tensor)` — forward (transformer + heads + **`apply_action_masks_torch`** + dist sample)
3. `actions.cpu().numpy()` — **GPU→CPU sync #1**
4. `env.step(clipped_actions)` → `RustOrbitWarsVecEnv.step_wait` ([orbit_env.py:520-565](python_version/orbit_env.py:520))
   - opponent forward (if any) → assemble `_nn_buf`
   - `env.step_compile(...)` — Rust call, GIL released
   - per-env Python loop building `infos` dict ([orbit_env.py:557-563](python_version/orbit_env.py:557))
5. `for idx, done in enumerate(dones): ...` timeout bootstrap loop ([on_policy_algorithm.py:236-245](python_version/sb4/common/on_policy_algorithm.py:236)) — `obs_to_tensor` + `predict_values` per done env (and `predict_values` itself runs the **transformer + apply_action_masks_torch again**, which is wasted work since the value head doesn't need the mask)
6. `rollout_buffer.add(...)` — does `value.clone().cpu().numpy().flatten()` + `log_prob.clone().cpu().numpy()` → **GPU→CPU sync #2 + #3** ([buffers.py:475-476](python_version/sb4/common/buffers.py:475))

Per-forward mask cost in [orbit_env.py:244-257](python_version/orbit_env.py:244) `_action_masks_torch`:
- `target_active[:, None, :].expand(B, 44, 88).clone()` — materializes `(B, 44, 88)` bool every call
- `diag` `(44, 88)` reallocated every call
- `apply_action_masks_torch` then does `.reshape().clone()` on the logits as well ([orbit_env.py:262](python_version/orbit_env.py:262))
- Called inside `forward()` AND inside `evaluate_actions()` during the PPO update — i.e. once per env-step plus once per minibatch sample.

Rust **already returns** `source_mask` and `target_mask` from `step_compile` — Python is recomputing identical info on GPU.

---

## Plan

### Phase A — Establish baselines + isolate the regression (no edits)

The 8× cliff on `bench_wrapper raw` (which has zero Python policy work) is the headline. Before doing anything else we need numbers that pinpoint **which** Rust call regressed.

Run all three modes of `bench_wrapper.py` and record numbers in `OPTIMIZING.md`:

```
python python_version/bench_wrapper.py raw          # pure Rust ceiling
python python_version/bench_wrapper.py vecenv       # rust_random opp (Rust-side sampling)
python python_version/bench_wrapper.py onnx         # ONNX opp on CPU
python python_version/bench_wrapper.py profile raw
python python_version/bench_wrapper.py profile vecenv
python python_version/bench_wrapper.py profile onnx
```

Then extend `bench_wrapper.py` (the only edit allowed in Phase A) to add a few diagnostic micro-benches that split the Rust call in two. The current `bench_raw` calls `env.step(actions)`; that returns a dict with **8** numpy arrays now (`obs, reward, done, action_mask, terminated, is_success, source_mask, target_mask` — Phase 3 confirmed this). Add:

- **`bench_step_only`** — call `env.step(actions)` and ignore the return (or store the dict but don't iterate it). Measures pure Rust + PyO3 array creation cost.
- **`bench_step_compile`** — call `env.step_compile(nn_buf, 0)` directly with zero learner action and zero opp action. This is the call that training actually uses; `step` is what `bench_raw` currently uses, so the two might not be apples-to-apples.
- **`bench_step_compile_no_target_mask`** — if/when we modify Rust to make target_mask optional, retest. (Only if Phase A points the finger at it. Marked as a stretch goal.)
- **`bench_num_agents`** — sweep `num_agents ∈ {1, 2, 4}` for `step_compile`. The seat-canonical transform runs **once per agent per env**; a 4×-on-num-agents scaling would localize the regression.
- **`bench_num_envs`** — sweep `NUM_ENVS ∈ {128, 256, 512, 1024, 2048, 4096}` for `step_compile`. If Rayon is healthy the cost-per-step should be roughly flat past CPU saturation; if not, parallelism regressed.
- **`bench_obs_size`** — drop the policy obs dim by skipping `opp_obs` extraction (`step` instead of `step_compile`) — gives a rough measure of how much of the cost is the larger obs serialization vs the env step itself.

Each new mode runs the same 10-step warmup + N-step measurement pattern as the existing benches. Output is one CSV-style line per config so we can paste straight into `OPTIMIZING.md`.

Decision tree after Phase A:
- If `bench_step_only` is fast but `bench_step_compile` is slow → regression is in the new Rust hot path inside `step_compile` (seat-canonical, target_mask, Φ shaping). Focus phase C on Rust.
- If both are slow → regression is core env step (not in `step_compile`-specific shaping). Focus on per-env loop, observation writer.
- If `num_agents` scaling is super-linear → seat-canonical transform per-agent is the culprit.
- If `num_envs` scaling regressed (cost-per-step rises faster than before) → Rayon parallelism is broken on this branch.

### Phase B — Profile the Rust hot path

Use `py-spy` (sampling profiler) and Rust-side timing markers to find where the seconds-per-step go. Plan steps:

1. Run `py-spy record --rate 500 -- python python_version/bench_wrapper.py raw` and `... vecenv` for ~30 s each. Save flamegraph SVGs into `profiles/`.
2. If `py-spy` shows most time in PyO3 array construction or numpy alloc, the regression is the wider return tuple (8 arrays now, was fewer). If it shows time inside Rust we drop to step 3.
3. Add cheap timing markers in Rust around the four big phases of `step_compile` (compile actions, step envs, write obs/masks, build PyDict). Put them behind a `#[cfg(feature="bench-timers")]` so they don't ship in release builds. Print accumulated millis per phase per N steps.
   - **NOTE:** This involves editing Rust + rebuilding `orbit_wars_rs`. If the user prefers not to rebuild, we substitute by adding `chrome::trace` style logging via a thread-local timer, or by writing a separate Rust micro-bench in the existing crate. We will ask the user before rebuilding.
4. Optionally use `cargo flamegraph` against a Rust-only main that runs `VectorizedOrbitWars::step_compile` in a loop — purely Rust, no Python overhead, nails the regression to a function.

Also build a small **CPU training-shaped harness** at `python_version/bench_train_loop.py` to make sure no Python regression hides in our shadow. It runs a CPU `OrbitWarsTransformerPolicy` against `RustOrbitWarsVecEnv` for ~256 steps and prints per-component `time.perf_counter()` breakdown: obs→tensor, policy forward, action→numpy, env.step, buffer.add. This is secondary — only diagnostic.

### Phase C — Optimizations, applied + measured one at a time

Each optimization gets its own entry in `OPTIMIZING.md`: hypothesis, change, before/after numbers, `% gain`. Phase A's diagnostic results decide the order — what follows is a prioritized menu, with the **Rust-side items first** because that's where the 8× regression lives.

**C1. Reclaim Rayon parallelism in `step_compile`** *(if Phase A shows num_envs scaling is broken)*
- Inspect `step_compile` in `src/lib.rs` to confirm the per-env section is still inside `par_iter_mut().zip(...).for_each(...)` and that no `&mut self` borrow forces sequentialization.
- Check the new seat-canonical transform code in `src/env.rs:200-325` — if it allocates a `Vec<Planet>` per env per agent, replace with a stack-allocated `[..; MAX_PLANETS]` or with index permutation arrays held inside the env struct (zero alloc).
- Verify the new `target_mask` write isn't holding a global lock or shared `RwLock` over a writer.
- Expected gain: large (this is the most likely cause of the cliff).

**C2. Cache the seat-canonical permutation per env**
- The seat-canonical transform partitions planets into mine/enemy in canonical order. Planet positions are constant for an episode (or change rarely). Compute the canonical index permutation **once at episode reset**, store on the env struct, and reuse every step. The per-step writer just dereferences the cached perm.
- Expected gain: medium-large; per-step transform-and-sort goes from O(MAX_PLANETS × num_agents) to O(MAX_PLANETS × num_agents) of pure copy.

**C3. Make `target_mask` and `source_mask` cheap or optional**
- If the Rust env writes both masks unconditionally on every `step_compile` and the Python side only sometimes consumes them, add a `with_masks: bool` flag on `step_compile` (or two variants). When `False`, skip the writes — saves ~2× B × num_agents × (MAX_PLANETS + 88) bytes/step of memory traffic.
- Even when `True`, fuse the mask write into the same loop as the obs write so we only walk the planet list once per env per agent.

**C4. Fuse / reduce the PyDict construction in `step_compile` return**
- `step_compile` now returns 8 numpy arrays. Each PyArray construction takes the GIL briefly. Options:
  - Return a tuple of arrays (faster than dict in PyO3) and adapt the Python side.
  - Or pre-allocate one big buffer once on the Python side and have Rust write into it (`numpy::IntoPyArray::into_pyarray` reuses if compatible).
- Expected gain: small but free.

**C5. Drop opp_obs when num_agents == 1**
- `step_compile` always writes `opp_obs` of shape `(B, num_opps, OBS_DIM)`. For 1-player runs `num_opps == 0`, return an empty 0-byte placeholder. Already true? — verify and skip alloc if so.

**C6. Increase `--num-envs`** *(if Phase A shows headroom)*
- Default 128. From the bench sweep, pick the elbow point and update `train_self_play_aut.py` default + adjust `auto_n_steps` accordingly. Document the speed vs. wall-time tradeoff.

**C7. (Python-side, if any regression remains after C1-C6)**
- C7a. Skip mask recomputation in Python — consume Rust-side `source_mask`/`target_mask`. Rewrite `apply_action_masks_torch` to take precomputed masks. Plumb through RolloutBuffer for the train pass too.
- C7b. Vectorize `_action_masks_numpy` (random/ONNX opp): drop the `np.broadcast_to(...).copy()` of `(B, 44, 88)` — keep the `(B, 88)` `target_active` and apply the diagonal bias inside `_sample_masked_indices` directly.
- C7c. Cut redundant copies in `step_wait`: skip `infos` Python loop when `not dones.any()`; remove the `terminal_obs` fallback (Rust no longer emits that key).
- C7d. ONNX-export / CPU-pin the opponent path so opponent inference doesn't share the learner GPU. Verify `SB3Opponent` honors `device="cpu"` in `resolve_gen_opponent`.
- C7e. Keep `values`/`log_probs` off the per-step CPU sync path: bulk-copy at end of rollout instead of `.clone().cpu().numpy()` per step.

**C8. Stretch / experimental**
- `torch.compile(self.features_extractor, mode="reduce-overhead")` after correctness check.
- Pinned-memory obs transfer with `non_blocking=True`.
- bf16 on the learner forward via `autocast` (already partially used).

### Phase D — Final verification

After Phase C is done (or after each major item), rerun:
- `bench_wrapper.py raw`, `vecenv`, `onnx` at the chosen `--num-envs` — record final fps.
- `bench_train_loop.py` — record final per-component breakdown.
- `cProfile` and `py-spy` once more to confirm the new hot path makes sense.
- Update `OPTIMIZING.md` with cumulative `% gain` per item and a final aggregate.

Target: at minimum recover the 8× regression on `bench_wrapper raw` (back to >250k). Stretch goal: exceed prior baseline thanks to fewer redundant computations.

User runs the actual training when GPU frees up.

---

## Critical files

- [python_version/orbit_env.py](python_version/orbit_env.py) — `_action_masks_torch` (244), `apply_action_masks_torch` (260), `RustOrbitWarsVecEnv.step_wait` (520), `EntityTransformerExtractor.forward` (736), `OrbitWarsTransformerPolicy.forward` (817), opponents (842–950).
- [python_version/sb4/common/on_policy_algorithm.py](python_version/sb4/common/on_policy_algorithm.py) — `collect_rollouts` (194-268).
- [python_version/sb4/common/buffers.py](python_version/sb4/common/buffers.py) — `RolloutBuffer.add` (440-479), `_get_samples` (508).
- [python_version/sb4/ppo/ppo.py](python_version/sb4/ppo/ppo.py) — train loop, where `evaluate_actions` is called per minibatch.
- [python_version/bench_wrapper.py](python_version/bench_wrapper.py) — extend with NUM_ENVS sweep + add new modes.
- (new) `python_version/bench_train_loop.py` — CPU stress harness.
- (new) `OPTIMIZING.md` — running gain log at repo root.
- Rust side (read-only for this plan): `src/lib.rs` `step_compile`, `src/env.rs` mask + observation writers — confirms `source_mask`/`target_mask` are already paid for.

## Verification

Without GPU we can't measure end-to-end training fps. Instead:
- Phase A baseline numbers from `bench_wrapper.py` reproduce on demand.
- Phase B `bench_train_loop.py` produces stable per-component microsecond breakdowns; each C-item must improve the relevant component without regressing others.
- A standalone unit test confirms `apply_action_masks_torch(obs)` (old) and `apply_action_masks_torch(precomputed_masks)` (new) produce identical action distributions on a fixed random seed — protects correctness during C1.
- After Phase D, hand the branch back to the user; they validate against real GPU training and confirm fps recovery.