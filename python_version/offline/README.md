# Offline RL pipeline (replays → V3.1 BC → PPO finetune)

Turns a corpus of Kaggle `orbit_wars` replay JSONs into a behavior-cloned V3.1
policy, then warm-starts the existing self-play PPO from it.

```
replays/*.json
   │  (1) build_manifest.py        index (episode, seat) rows
   ▼
manifest.jsonl
   │  (2) extract_transitions.py   obs + V3.1 labels (trajectory targets, masks)
   ▼
shards/shard_*.npz + stats.json
   │  (3) train_bc_v31.py          masked per-planet cross-entropy
   ▼
bc_v31.pt  (policy state_dict)
   │  (4) train_v3_off_1.py --bc-init bc_v31.pt
   ▼
self-play PPO finetune
```

Pipeline commands (steps 1–4) run from `python_version/` with the project venv
(`../.venv/Scripts/python.exe` on Windows; the server's venv otherwise). The
one-time build (step 0) runs from the repo root.

## How the target is identified (ground truth, not angle)
The policy acts in a seat-canonical, index-based space — *not* the replay's raw
`[from_planet_id, angle, num_ships]`. The **target** of each launch is recovered
by **fleet-trajectory tracing**: follow the launched fleet by id through the
replay to the planet it actually reaches (`trace_launched_fleet`), then map that
planet to its seat-canonical target slot. This is ground truth.

Angle matching is **deliberately not used** to pick targets: firing angle is
degenerate — collinear planets (near vs. far along one bearing) share an almost
identical intercept angle, so even an exact angle match mislabels the target
~17% of the time (verified with `debug_disagreement.py`: the trajectory planet
was closer to the actual arrival in 1031/1031 disagreements, median 1.3 vs 53
units). The Rust engine (`debug_compile_v3_action_row`) is still used to (a)
check a source can legally launch and (b) confirm the true target is an emittable
V3.1 slot, and `send-all == source ship count` gives the partial check.

Two masks let us keep maximum launch signal without ever teaching a wrong target:
- `slot_mask`   — supervise the launch (fire/hold) decision.
- `target_mask` — supervise the target, only where the fleet was traced.

Masked (excluded) cases: **partial fleet** (V3.1 is send-all-only), **duplicate**
launches from one planet, **unrepresentable** (true target not an engine slot),
**insufficient** (source has no legal target). A full-send launch whose fleet
can't be traced (in flight at episode end) supervises launch only.

## 0. (one-time) build the Rust extension on the server
The pipeline imports `orbit_wars_rs`. Build it once **from the repo root** (where
`Cargo.toml` lives) into the venv:
```
maturin develop --release          # needs cargo on PATH; see root README.md
```

## 1. Manifest
```
python -m offline.build_manifest \
    --replay-dir ../archive/isaiah_subset_10/replays \
    --out        ../archive/offline/manifest.jsonl
```

## 2. Extract (validate on the subset FIRST)
Fast default path (Rust episode extractor):
```
python -m offline.extract_transitions \
    --manifest   ../archive/offline/manifest.jsonl \
    --out-dir    ../archive/offline/shards \
    --shard-size 50000
```
One-time correctness check on a new corpus (slower — see note):
```
python -m offline.extract_transitions ... --round-trip-check
```
> The fast Rust episode extractor only runs when `--episode-extractor rust`
> (default), `--validity obs`, `--trace rust`, `--labeler rust`, trajectory on,
> **and** `--round-trip-check` is NOT set. Any of `--round-trip-check`,
> `--validity compile`, `--labeler python`, `--trace {index,scan}`,
> `--episode-extractor python`, or `--no-trajectory` falls back to the per-step
> Python loop (the verification oracle). So `--round-trip-check` is a slow
> verification mode, not the production path.

**Inspect `shards/stats.json` before scaling.** Gates:
- `clean_frac` ≈ 0.7 (full-send launches with a traced target). `launch_only` is
  full-send launches whose fleet was still in flight at episode end (launch
  supervised, target not).
- `masked_frac` ≈ 0.2–0.3, dominated by `partial` (genuine reserve-keeping that
  V3.1 can't represent). A spike toward ~1.0 (mostly `partial`) is the canary
  for a **temporal misalignment**: the observation at row i is the *post*-action
  state, so the extractor pairs `(obs[i-1], action[i])`. If a new corpus uses
  the opposite convention, "send-all" is computed on the depleted post-action
  planet and every launch looks partial.
- `round_trip_mismatch` should be ~0.

Run `python -m offline.debug_disagreement --manifest ...` to re-verify (on any
new corpus) that trajectory beats angle — it should win ~100% of disagreements.

Curation flags: `--winners-only`, `--teams "Isaiah,Vadasz"`, `--max-episodes N`.
Max-data default keeps winners **and** losers (terminal reward is stored per
transition for later down-weighting).

For repeated Python-oracle benchmark/training runs, prewarm the parsed replay
cache once:
```
python -m offline.build_replay_cache \
    --manifest  ../archive/offline/manifest.jsonl \
    --cache-dir ../archive/offline/replay_cache
```
Then pass `--cache-dir ../archive/offline/replay_cache --episode-extractor python`
to extraction. The cache stores the exact parsed replay object and invalidates by
replay mtime+size; the default Rust episode extractor parses replay JSON directly
in Rust.

## Diagnostics & verification (offline/)
Run any of these on a manifest to (re)validate or profile a corpus:

| tool | purpose |
|---|---|
| `verify_mask.py` | obs-derived validity == engine-compile validity (0 mismatches expected) |
| `debug_disagreement.py` | adjudicates trajectory vs angle target id (trajectory should win ~100%) |
| `profile_masks.py` | fine-grained breakdown of why moves are masked (partial / unrepresentable / …) |
| `microbench_trace.py` | times scan vs Python-index vs Rust-index fleet tracing + asserts identical dests |
| `bench_extract.py` | re-proves compile-vs-obs byte-identical and reports episodes/s, steps/s |
| `microtime_rust.py` | per-op Rust timing (set_state / caches / obs write) on a heavy state |

To prove a config is correct, diff its shards against the oracle
(`--episode-extractor python --labeler python --trace scan --validity compile`):
every array (labels, masks, reward, ids, **and obs**) must be byte-identical.

## 3. Behavioral cloning
Architecture flags **must match** what you pass to `train_v3_off_1.py`
(defaults already match `train_v3_4.py`: `d_model=128 nhead=4 num_layers=2`).
```
python train_bc_v31.py \
    --shards "../archive/offline/shards/shard_*.npz" \
    --out    ../checkpoints_for_training/bc_v31.pt \
    --epochs 20 --batch-size 1024 --lr 3e-4 --value-coef 0.5
```
Watch `val Lacc` (launch accuracy) and `val Tacc` (target accuracy). The best
val checkpoint is saved to `--out` with a `.meta.json` recording `policy_kwargs`.

### Clone only the winners
By default the shards keep winners **and** losers, so plain BC imitates losing
play as much as winning play (on the isaiah corpus ~53% of rows are losing
seats). To clone only the winning seat's moves, either filter at the data level
(`offline.extract_transitions --winners-only`, needs the raw replays) **or**
filter at train time on already-extracted shards:
```
python train_bc_v31.py --shards "...shard_*.npz" --out ...bc_v31_winners.pt \
    --epochs 20 --batch-size 1024 --winners-only
```
`--winners-only` drops every row with `reward <= 0` and forces `--value-coef 0`
(all kept rows have reward `+1`, so the value MSE carries no signal — use
`train_win_value_v32.py` for `P(win | state)`). In 4-player games this keeps just
the winner's seat; the three opponents still appear inside that seat's
observation, they are simply never used as imitation targets. The one-shot driver
`train_winners_bc.sh` runs the preflight split report + this training (and chains
the PPO finetune when `WITH_PPO=1`).

`--max-step N` caps how deep into each game is cloned: only transitions with
`step < N` are used (so `--max-step 250` trains on steps 0..249). Default 500
keeps every step (games run to ~499). Combine with `--winners-only` freely.

## 4. PPO finetune from BC weights
```
python train_v3_off_1.py \
    --run-name off1 --save-dir ../checkpoints_for_training \
    --bc-init ../checkpoints_for_training/bc_v31.pt \
    --num-envs ...   # plus the usual train_v3_4 flags
```
`--bc-init` loads the BC `state_dict` into the fresh PPO policy at the first
generation (only when not resuming from a prior checkpoint). Keep architecture
flags identical to step 3.

## 5. Offline V3.2 win-value model
The V3.2 policy is V3.1-compatible and adds an auxiliary head:
`policy.predict_win_proba(obs) -> P(win | state)`. Train that head directly from
the same offline shards:

```
python train_win_value_v32.py \
    --shards "../archive/offline/shards/shard_*.npz" \
    --out    ../checkpoints_for_training/win_value_v32.pt \
    --init   ../checkpoints_for_training/bc_v31.pt \
    --epochs 10 --batch-size 2048 --lr 3e-4 \
    --train-scope head --label-smoothing 0.05 --balance-outcome
```

Output files:
- `win_value_v32.pt` is the best bare V3.2 policy `state_dict`.
- `win_value_v32.pt.meta.json` records architecture, split, initialization, and
  calibration metrics.
- `win_value_v32.pt.final.pt` is the final epoch state.

Training scopes:
- `head`: train only `win_value_net.*`; safest default for BC/PPO warm starts.
- `critic`: train the win head plus the shared entity encoder/critic path; use
  after head-only plateaus.
- `all`: train the entire policy module; useful for experiments, not the first
  production run.

For a cheap implementation smoke test, cap rows and use CPU:

```
python train_win_value_v32.py \
    --shards "../archive/offline/shards/shard_*.npz" \
    --out ../checkpoints_for_training/win_value_v32_smoke.pt \
    --epochs 1 --batch-size 512 --max-train-rows 2048 --max-val-rows 1024 \
    --device cpu --d-model 16 --num-layers 1
```

For the full server corpus, keep `--train-scope head` first, initialize from the
best BC or PPO warm-start checkpoint whose architecture matches the flags, then
compare Brier/ECE and replay value curves before trying `--train-scope critic`.

## Scaling notes
The fast path is `--episode-extractor rust --validity obs --trace rust
--labeler rust` with uncompressed shards (the default). Verification paths remain
available and have been checked byte-identical on subset_10:

- **Rust episode extraction (default).** `--episode-extractor rust` parses replay
  JSON, installs each replay state, builds all-seat observations, traces fleet
  targets, inverts V3.1 labels, and returns shard-ready arrays in one extension
  call per replay. `--episode-extractor python` keeps the step/seat Python loop
  as the oracle.

- **obs-mask validity (default).** Targets come from trajectory, so the only
  thing the old 88-compiles-per-step `_build_angle_table` provided was the
  (source × target) validity mask + can-launch set — which already exists in the
  observation's target-mask block. `obs_validity(obs)` reads it directly, with
  **no engine compiles**. Measured ~13× faster per episode (9.1 → 0.7 s/ep on
  subset_10). `--validity compile` restores the slow path for re-verification.
- **multiprocessing.** `--workers N` runs N processes over episodes (each with
  its own Rust env), writing `shard_w<i>_*.npz` and merging counters. Near-linear
  in cores at scale.
- **batched obs (default).** `debug_all_v3_observations` computes a step's V3
  caches once and writes all seats, instead of one cache recompute per seat.
  ~16% faster on subset_10 (2p halves / 4p quarters the cache computes), byte-
  identical. `--no-batch-obs` reverts to per-seat calls for verification.
- **Rust fleet-index trajectory (default).** `--trace rust` resolves targets via
  a compiled one-pass-per-episode fleet index. It preserves the legacy uniqueness,
  arrival-distance, and `max_rows` semantics, but avoids Python's per-launch
  O(L*F) fleet scans. `--trace index` keeps the Python index and `--trace scan`
  keeps the legacy scanner for verification; all three are byte-identical on
  subset_10. Extraction also prefilters duplicate/off-seat/partial moves before
  tracing, since those slots are masked and can never supervise a target.
- **Rust label inversion (default).** `--labeler rust` moves V3.1 launch/target
  label construction, masks, duplicate/partial/unrepresentable accounting, and
  obs-mask validity application into the extension. `--labeler python` keeps the
  original implementation as the oracle; Python vs Rust labels are byte-identical
  on subset_10.
- **parsed replay cache for Python oracle runs.** `--cache-dir <dir>` loads
  replay dicts from a binary pickle cache after the first parse. Use
  `offline.build_replay_cache` to prewarm this when running
  `--episode-extractor python`; the Rust episode extractor parses directly in
  Rust and does not use this cache.
- **fast packed shard writes.** Shards are written with `np.savez` by default and
  direct Rust episode batches are packed up to `--shard-size` without a
  per-transition Python loop. Add `--compress-shards` only when disk space
  matters more than extraction speed.

```
# thousands of replays, e.g. 16 cores:
python -m offline.extract_transitions --manifest <full>.jsonl \
    --out-dir <shards> --shard-size 50000 --workers 16
```
Subset_10 measurement on this branch: best observed fast path was 7.2 episodes/s,
3.4k game-steps/s, and 10.4k seat-steps/s at 16 workers. Single-worker measured
2.5 episodes/s, 1.2k game-steps/s, and 3.6k seat-steps/s. Larger corpora should
scale better than subset_10 because process startup and tiny-corpus overhead are
amortized.

- `train_bc_v31.iter_batches` streams one shard at a time, so dataset size is
  bounded by shard size, not total corpus.
