# Offline Replay Pipeline

This package turns Kaggle `orbit_wars` replay JSON into V3.1/V3.2 training
data. It builds a replay manifest, extracts sharded observations and labels,
checks mask/trajectory correctness, and feeds the top-level BC and win-value
trainers in `python_version/`.

The labels are seat-canonical V3.1 actions. Targets are recovered by tracing the
launched fleet to the planet it actually reaches; angle matching is intentionally
not used because collinear planets can share nearly identical firing angles.
Masks keep launch supervision while dropping target labels for partial,
duplicate, unrepresentable, or otherwise unsafe cases.

## Quick Start

Setup is from the repo root. The local venv is Python 3.13.14; use Python 3.10+
with the pinned dependencies and build the Rust extension before extraction.

```powershell
# from repo root
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m maturin develop --release
cd python_version
```

Build a manifest, extract shards, and train BC:

```powershell
..\.venv\Scripts\python.exe -m offline.build_manifest `
  --replay-dir ../archive/isaiah_subset_10/replays `
  --out ../archive/offline/manifest.jsonl

..\.venv\Scripts\python.exe -m offline.extract_transitions `
  --manifest ../archive/offline/manifest.jsonl `
  --out-dir ../archive/offline/shards `
  --shard-size 50000

..\.venv\Scripts\python.exe train_bc_v31.py `
  --shards "../archive/offline/shards/shard_*.npz" `
  --out ../checkpoints_for_training/bc_v31.pt `
  --epochs 20 --batch-size 1024 --lr 3e-4 --value-coef 0.5
```

Useful extraction filters:

```powershell
..\.venv\Scripts\python.exe -m offline.extract_transitions --help
..\.venv\Scripts\python.exe train_bc_v31.py --shards "../archive/offline/shards/shard_*.npz" --out ../checkpoints_for_training/bc_v31_winners.pt --winners-only
..\.venv\Scripts\python.exe train_bc_v31.py --shards "../archive/offline/shards/shard_*.npz" --out ../checkpoints_for_training/bc_v31_4p.pt --num-players 4
```

## Checks and Diagnostics

Inspect `../archive/offline/shards/stats.json` before scaling. `round_trip_mismatch`
should be near zero, `clean_frac` should be healthy, and a `masked_frac` spike
near 1.0 usually means the replay observation/action timing is misaligned.

```powershell
..\.venv\Scripts\python.exe -m offline.extract_transitions --manifest ../archive/offline/manifest.jsonl --out-dir ../archive/offline/shards_check --round-trip-check
..\.venv\Scripts\python.exe -m offline.verify_mask --manifest ../archive/offline/manifest.jsonl
..\.venv\Scripts\python.exe -m offline.debug_disagreement --manifest ../archive/offline/manifest.jsonl
..\.venv\Scripts\python.exe -m offline.profile_masks --manifest ../archive/offline/manifest.jsonl
..\.venv\Scripts\python.exe -m offline.bench_extract --help
```

For repeated Python-oracle runs, prewarm parsed replays:

```powershell
..\.venv\Scripts\python.exe -m offline.build_replay_cache `
  --manifest ../archive/offline/manifest.jsonl `
  --cache-dir ../archive/offline/replay_cache
```

Then pass `--cache-dir ../archive/offline/replay_cache --episode-extractor python`
to `offline.extract_transitions`.

## Downstream Training

Warm-start PPO from a BC checkpoint:

```powershell
..\.venv\Scripts\python.exe train_v3_off_1.py `
  --run-name off1 `
  --save-dir ../checkpoints_for_training `
  --bc-init ../checkpoints_for_training/bc_v31.pt
```

Train the V3.2 win-probability head from the same shards:

```powershell
..\.venv\Scripts\python.exe train_win_value_v32.py `
  --shards "../archive/offline/shards/shard_*.npz" `
  --out ../checkpoints_for_training/win_value_v32.pt `
  --init ../checkpoints_for_training/bc_v31.pt `
  --epochs 10 --batch-size 2048 --lr 3e-4 `
  --train-scope head --label-smoothing 0.05 --balance-outcome
```
