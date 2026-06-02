# Offline RL pipeline (replays → V3.1 BC → PPO finetune)

Turns a corpus of Kaggle `orbit_wars` replay JSONs into a behavior-cloned V3.1
policy, then warm-starts the existing self-play PPO from it.

```
replays/*.json
   │  (1) build_manifest.py        index (episode, seat) rows
   ▼
manifest.jsonl
   │  (2) extract_transitions.py   set engine state → obs + masked V3.1 labels
   ▼
shards/shard_*.npz + stats.json
   │  (3) train_bc_v31.py          masked per-planet cross-entropy
   ▼
bc_v31.pt  (policy state_dict)
   │  (4) train_v3_off_1.py --bc-init bc_v31.pt
   ▼
self-play PPO finetune
```

All commands run from `python_version/` with the project venv
(`../.venv/Scripts/python.exe` on Windows; the server's venv otherwise).

## Why labels are derived through the engine
The policy acts in a seat-canonical, index-based space — *not* the replay's raw
`[from_planet_id, angle, num_ships]`. `replay_codec.py` sets the Rust engine to
each step's exact state and uses `debug_compile_v3_action_row` to discover, per
source planet, the firing angle to every reachable target. The recorded move is
matched to the nearest target (the **angle→target** inversion). V3.1 can only
"send all" from a planet, so any **partial fleet, ambiguous target, duplicate,
or unreachable target is masked** (no BC gradient) instead of mislabeled.

## 0. (one-time) build the Rust extension on the server
The pipeline imports `orbit_wars_rs`. Build it where the data lives:
```
maturin develop --release          # or the project's usual build step
```

## 1. Manifest
```
python -m offline.build_manifest \
    --replay-dir ../archive/isaiah_subset_10/replays \
    --out        ../archive/offline/manifest.jsonl
```

## 2. Extract (validate on the subset FIRST)
```
python -m offline.extract_transitions \
    --manifest   ../archive/offline/manifest.jsonl \
    --out-dir    ../archive/offline/shards \
    --shard-size 50000 \
    --round-trip-check
```
**Inspect `shards/stats.json` before scaling.** Gates:
- `angle_delta.p90` small (≈ the demonstrators aim like the engine) → target
  inversion is trustworthy. If large/multimodal, tighten `--angle-tol` /
  `--ambiguity-margin` or switch to trajectory-based target id.
- `masked_frac` ≈ 0.2–0.4 expected (matches the measured partial-fleet rate).
  A spike toward ~1.0 (mostly `partial`) is the canary for a **temporal
  misalignment**: in this replay format the observation at row i is the
  *post*-action state, so the extractor pairs `(obs[i-1], action[i])`. If a new
  corpus uses the opposite convention, "send-all" gets computed on the depleted
  post-action planet and every launch looks partial.
- `round_trip_mismatch` should be ~0.

Curation flags: `--winners-only`, `--teams "Isaiah,Vadasz"`, `--max-episodes N`.
Max-data default keeps winners **and** losers (terminal reward is stored per
transition for later down-weighting).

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

## Scaling notes
- `extract_transitions` is embarrassingly parallel per episode — shard the
  manifest across processes/machines and merge `shards/` dirs.
- The per-(step,seat) inversion does `TARGET_INDEX_DIM` (88) engine compiles,
  each recomputing V3 caches. For very large corpora add a Rust
  `debug_target_angles(idx, player) → (44×88)` method (exposing the angles
  already in `compute_v3_step_caches`) and switch `_build_angle_table` to a
  single lookup — see the `offline-rl-pipeline` memory.
- `train_bc_v31.iter_batches` streams one shard at a time, so dataset size is
  bounded by shard size, not total corpus.
```
