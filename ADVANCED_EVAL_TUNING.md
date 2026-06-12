# Advanced Eval Tuning Setup

This is the staging plan for tuning the heuristic evaluator against
`archive/bowwow_fresh`. The actual weight fitting should wait for explicit
go-ahead.

## Target

The label is strict win probability:

- `1.0` only for the manifest seat with `won == true`.
- `0.0` for every other seat.
- There is no second-place or third-place reward.

## Stage 1: Feature Extraction

Extract fixed heuristic term values from replay states:

```powershell
cd C:\Builds\hackathon\claws-orbit\python_version
python -m offline.extract_advanced_eval_features `
  --manifest ..\archive\bowwow_fresh\manifest.jsonl `
  --out-dir ..\archive\bowwow_fresh\advanced_eval_features `
  --cache-dir ..\archive\bowwow_fresh\replay_cache `
  --step-stride 2 `
  --shard-size 200000
```

For a quick extractor smoke run:

```powershell
cd C:\Builds\hackathon\claws-orbit\python_version
python -m offline.extract_advanced_eval_features `
  --manifest ..\archive\bowwow_fresh\manifest.jsonl `
  --out-dir ..\archive\bowwow_fresh\advanced_eval_features_smoke `
  --cache-dir ..\archive\bowwow_fresh\replay_cache `
  --max-episodes 1 `
  --max-steps-per-episode 2 `
  --step-stride 8
```

Each feature shard contains raw term values, untuned score/value diagnostics,
seat, step, episode id, reward, and `term_names`.

## Stage 2: Weight Fitting

Only run this after approval:

```powershell
cd C:\Builds\hackathon\claws-orbit\python_version
python tune_advanced_eval_weights.py `
  --features "..\archive\bowwow_fresh\advanced_eval_features\advanced_eval_*.npz" `
  --out ..\archive\bowwow_fresh\advanced_eval_weights.json `
  --epochs 80 `
  --batch-size 8192 `
  --lr 0.015 `
  --l2 1e-4
```

The output JSON includes raw-space weights suitable for a future Rust config
loader, standardized weights for diagnostics, and train/validation metrics.

## Current Boundary

Ready to extract features and tune. The evaluator is still using the untuned
runtime weights until the tuning run is explicitly started and the resulting
profile is wired into Rust.
