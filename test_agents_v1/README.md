# `test_agents_v1`

Native Rust arena tooling for pitting Orbit Wars competitors against one another.

## Supported competitor types

- Rule-based keys: `random`, `rand_starter`, `rand_starter_better`, `starter`, `noop`
- SB3 checkpoints: `.zip`, `.pt`
- ONNX checkpoints: `.onnx`
- Python scripts: `.py`

There are two `.py` contracts:

- Normalized-policy scripts expose `act`, `opponent`, or `OPPONENT` and consume
  the same normalized `(B, num_opps, OBS_DIM)` tensor contract used by training.
- Kaggle-style scripts expose `agent(obs)` and are auto-adapted onto the
  training-standard seat-canonical slots. Their source-slot mapping, target-slot
  mapping, and comet-path data are now parity-tested against the Rust/training
  pipeline in both 2-player and 4-player modes.

Notebook agents (`.ipynb`) are not supported.

## Bootstrap and metadata

- Arena tools use `python_version/orbit_wars_rs_bootstrap.py` to import or
  install the newest local `orbit_wars_rs` wheel into the active environment.
- `--players auto` for learned checkpoints requires `<checkpoint>.meta.json`
  with `num_players`.
- If a learned checkpoint is missing `recommended_policy_mode`, arena tools now
  fail explicitly unless you pass `--policy-mode deterministic` or
  `--policy-mode stochastic`.
- If multiple learned checkpoints disagree on `recommended_policy_mode`, pass
  `--policy-mode` explicitly.
- Rule-based keys and `.py` scripts do not require sidecar metadata.

## Main workflows

`run_match.py`

- Rotated 1v1 duels
- 4-player free-for-all with four explicit competitors
- 4-player pairwise comparisons with `--fill random` or `--fill self`
- `--players auto` resolves learned checkpoints from `<checkpoint>.meta.json`
- If `--policy-mode` is omitted, learned checkpoints inherit the shared
  metadata value for `recommended_policy_mode`

Examples:

```powershell
python test_agents_v1\run_match.py starter random --n 20
python test_agents_v1\run_match.py rl\checkpoints\training_stage_1\self_play__4.zip starter --n 50 --policy-mode stochastic
python test_agents_v1\run_match.py a.zip b.onnx c.zip starter --players 4 --n 12
python test_agents_v1\run_match.py a.zip b.zip --players 4 --fill random --n 20 --policy-mode deterministic
python test_agents_v1\run_match.py test_agents_v1\rule_agents\lb-001.py random --n 20
```

`tournament.py`

- Runs all pairwise matchups across a competitor list
- Produces a pairwise win matrix
- Produces an Elo-style leaderboard summary

Examples:

```powershell
python test_agents_v1\tournament.py starter random rand_starter --n 10
python test_agents_v1\tournament.py a.zip b.zip c.onnx --players 4 --fill random --n 8 --policy-mode stochastic
```

`smoke_test.py`

- Runs a single native Rust match and prints action-legality diagnostics
- Uses metadata-driven player count in `--players auto`
- Requires either sidecar `recommended_policy_mode` or an explicit `--policy-mode`

Example:

```powershell
python test_agents_v1\smoke_test.py rl\checkpoints\training_stage_1\self_play__4.zip --opponent random --policy-mode stochastic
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

Examples:

```powershell
python test_agents_v1\diagnostics.py rl\checkpoints\training_stage_1\self_play__4.zip --episodes 4 --policy-mode stochastic
python test_agents_v1\diagnostics.py rl\checkpoints\training_stage_1\self_play__4.zip --episodes 4 --probe-all
```

## Replays

`watch.py`

- Runs one native Rust match
- Saves structured JSON replay logs into `test_agents_v1\replays\`
- Updates `test_agents_v1\replay_data.js` so `viewer.html` can render the latest replay
- Maintains `test_agents_v1\replays\index.json` for replay browsing

Examples:

```powershell
python test_agents_v1\watch.py starter random
python test_agents_v1\watch.py a.zip b.onnx --policy-mode deterministic --open
python test_agents_v1\watch.py test_agents_v1\rule_agents\lb-001.py random --open
```

## Ratings and fairness

- 1v1 matchups rotate seats every game
- 4-player explicit free-for-all rotates the whole roster every game
- `run_match.py --seat-schedule grouped` groups explicit 4-player free-for-all
  games by board seed and A's physical seat, running all six B/C/D
  arrangements before advancing to the next seat
- `--fill self` uses `A,B,A,B` with rotation
- Pairwise summaries use win counts plus Wilson lower-bound style confidence reporting in `run_match.py`
- Tournament rankings use the pairwise results matrix plus an Elo-style aggregate score
- Arena CLIs print the resolved player count, fill mode, and policy mode before running

## Notes

- The arena is Rust-native end to end: normalized-policy competitors act on the
  same observation/action contract used during training.
- Kaggle-style `.py` agents remain supported through the adapter path instead of
  being treated as second-class or legacy-only.
- Match series run through `VectorizedOrbitWars` with batched `step_compile()`
  calls. For large runs like `--n 100`, use `--parallel-envs 100` to keep the
  whole matchup vectorized in Rust.
- New checkpoints saved from `python_version\train_self_play_aut.py` write
  `<checkpoint>.meta.json` with `num_players` and `recommended_policy_mode`.
