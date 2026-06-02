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
```
python -m offline.extract_transitions \
    --manifest   ../archive/offline/manifest.jsonl \
    --out-dir    ../archive/offline/shards \
    --shard-size 50000 \
    --round-trip-check
```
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
Two optimizations are built in (both verified byte-identical to the slow path on
subset_10 — see `offline.verify_mask` and `--validity compile`):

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

```
# thousands of replays, e.g. 16 cores:
python -m offline.extract_transitions --manifest <full>.jsonl \
    --out-dir <shards> --shard-size 50000 --workers 16
```
Rule of thumb: ~0.7 s/episode single-process, divided by worker count. ~5000
replays go from ~12 h (old compile path, 1 proc) to a few minutes.

- `train_bc_v31.iter_batches` streams one shard at a time, so dataset size is
  bounded by shard size, not total corpus.
