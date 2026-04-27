# `test_agents_v1`

Native Rust arena tooling for pitting Orbit Wars competitors against one another.

## Supported competitor types

- Rule-based keys: `random`, `rand_starter`, `rand_starter_better`, `starter`, `noop`
- SB3 checkpoints: `.zip`, `.pt`
- ONNX checkpoints: `.onnx`

Legacy Kaggle-style `.py` / `.ipynb` agents are intentionally not first-class in this Rust-native arena yet.

## Main workflows

`run_match.py`

- Rotated 1v1 duels
- 4-player free-for-all with four explicit competitors
- 4-player pairwise comparisons with `--fill random` or `--fill self`
- `--players auto` resolves learned checkpoints from `<checkpoint>.meta.json`
- Learned checkpoints default to `--policy-mode stochastic`

Examples:

```powershell
python test_agents_v1\run_match.py starter random --n 20
python test_agents_v1\run_match.py rl\checkpoints\training_stage_1\self_play__4.zip starter --n 50
python test_agents_v1\run_match.py a.zip b.onnx c.zip starter --players 4 --n 12
python test_agents_v1\run_match.py a.zip b.zip --players 4 --fill random --n 20
python test_agents_v1\run_match.py a.zip random --n 100 --parallel-envs 100 --policy-mode stochastic
```

`tournament.py`

- Runs all pairwise matchups across a competitor list
- Produces a pairwise win matrix
- Produces an Elo-style leaderboard summary

Example:

```powershell
python test_agents_v1\tournament.py starter random rand_starter --n 10
python test_agents_v1\tournament.py a.zip b.zip c.onnx --players 4 --fill random --n 8
```

`smoke_test.py`

- Runs a single native Rust match and prints action-legality diagnostics
- Defaults learned checkpoints to metadata-driven player count plus stochastic inference

Example:

```powershell
python test_agents_v1\smoke_test.py rl\checkpoints\training_stage_1\self_play__4.zip --opponent random
```

`diagnostics.py`

- Measures action quality before a long retrain
- `--probe-all` compares 2-player and 4-player inference under both deterministic and stochastic modes
- Reports:
  - `launch_rate`
  - `legal_launch_rate`
  - `self_target_rate`
  - `invalid_target_rate`
  - `compiled_launches_per_step`
  - head-to-head wins/losses vs the chosen opponent

Example:

```powershell
python test_agents_v1\diagnostics.py rl\checkpoints\training_stage_1\self_play__4.zip --episodes 4
python test_agents_v1\diagnostics.py rl\checkpoints\training_stage_1\self_play__4.zip --episodes 4 --probe-all
```

## Replays

`watch.py`

- Runs one native Rust match
- Saves structured JSON replay logs into `test_agents_v1\replays\`
- Updates `test_agents_v1\replay_data.js` so `viewer.html` can render the latest replay
- Maintains a simple `test_agents_v1\replays\index.json` for future replay browsing

Example:

```powershell
python test_agents_v1\watch.py starter random
python test_agents_v1\watch.py a.zip b.onnx --open
```

## Ratings and fairness

- 1v1 matchups rotate seats every game
- 4-player explicit free-for-all rotates the whole roster every game
- `--fill self` uses `A,B,A,B` with rotation
- Pairwise summaries use win counts plus Wilson lower-bound style confidence reporting in `run_match.py`
- Tournament rankings use the pairwise results matrix plus an Elo-style aggregate score
- Arena CLIs print the resolved player count, fill mode, and policy mode before running

## Notes

- The arena is Rust-native end to end: competitors act on the normalized observation contract used by training.
- Match series run through `VectorizedOrbitWars` with batched `step_compile()` calls. For large runs like `--n 100`, use `--parallel-envs 100` to keep the whole matchup vectorized in Rust.
- New checkpoints saved from `python_version\train_self_play_aut.py` also write `<checkpoint>.meta.json` with `num_players` and the recommended evaluation mode.
- Old learned checkpoints without sidecar metadata must be run with an explicit `--players 2` or `--players 4`.
- Replays are stable JSON plus a latest `replay_data.js` export so a richer web replay browser can be added later without changing the stored format.
