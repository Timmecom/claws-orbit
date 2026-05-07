# `test_agents_v2`

Pure-Python Orbit Wars arena tooling for pitting Kaggle-style competitors against one another without the Rust engine.

## Supported competitor types

- Built-in rule keys: `random`, `starter`, `noop`
- Kaggle-style Python scripts: `.py`
- Packaged Kaggle submissions: `.tar.gz`
- Raw SB3 checkpoints: `.zip`

All `v2` competitors are normalized to the same contract:

- `agent(obs) -> [[source_id, angle, ships], ...]`

This means rule scripts like `rule-agents\v2_value.py` can play directly against packaged RL submissions.

## Main workflows

`run_match.py`

- Rotated 1v1 duels
- 4-player free-for-all with four explicit competitors
- 4-player pairwise comparisons with `--fill random` or `--fill self`

Examples:

```powershell
python test_agents_v2\run_match.py starter random --n 20
python test_agents_v2\run_match.py rule-agents\v2_value.py submissions\smoke5__20_det.tar.gz --n 10
python test_agents_v2\run_match.py rl\checkpoints\training_stage_1\smoke1_0.zip rule-agents\v2_value.py --policy-mode deterministic --n 4
python test_agents_v2\run_match.py a.tar.gz b.tar.gz --players 4 --fill self --n 8
```

`tournament.py`

- Runs all pairwise matchups across a competitor list
- Produces a pairwise win matrix
- Produces an Elo-style leaderboard summary
- Caches pairing results across runs

`watch.py`

- Runs one pure-Python match
- Saves structured JSON replays into `test_agents_v2\replays\`
- Updates `test_agents_v2\replay_data.js`
- Opens the standalone `test_agents_v2\viewer.html` copy of the v1 viewer UI; keep manual viewer changes in sync with `test_agents_v1\viewer.html`

`human_play.py`

- Runs a 2-player local human-in-the-loop match against a chosen bot
- Starts a web UI bound to `127.0.0.1` for selecting planet launches one turn at a time
- Saves a normal replay JSON at game end, so the match can be reviewed in the standard viewer

Example:

```powershell
.venv\Scripts\python -m test_agents_v2.human_play --opponent starter --seat A --policy-mode deterministic --seed 0
```

`smoke_test.py`

- Runs one match and prints a compact summary

## Top-level scoring scripts

Three convenience scripts live at the repo root and orchestrate `tournament.py` for fully automated evaluation. Pairing results are cached in `tournament_cache.json`, so partial progress survives interruption and re-running with new agents only computes new pairings.

`score_agent.py`

- Scores a single agent against a fixed reference panel and writes a JSON report.
- Composite is the weighted average of per-opponent win rates (`light`: random + starter; `default`: + `rule-agents/v2_value.py`).

```bash
python score_agent.py rule-agents/v2_value.py --n 10
python score_agent.py submissions/run_v229_det.tar.gz --n 6 --panel default
python score_agent.py starter --n 4 --panel light --out report.json
```

`score_all.py`

- Auto-discovers all installed competitors (`random`, `starter`, `rule-agents/*.py`, `submissions/*.tar.gz`, optional `checkpoints_for_training/*.zip`), generates a tournament config, and invokes `tournament.py`.

```bash
python score_all.py --dry-run                 # roster + ETA only
python score_all.py --n 2                     # 29 agents, ~6.8h full run
python score_all.py --include-checkpoints     # also include .zip (needs Rust env)
python score_all.py --include "smoke7|v229"   # regex include/exclude
```

`run_score_all.sh`

- Bash wrapper that picks a preset and writes a timestamped log under `logs/`.
- Extra arguments after the mode are forwarded to `score_all.py`.

```bash
./run_score_all.sh dry-run                    # roster preview, no games
./run_score_all.sh quick                      # 10-agent subset, n=4 (~30 min)
./run_score_all.sh full                       # all 29 agents, n=2 (~6.8h)
./run_score_all.sh background                 # nohup'd full run, prints PID
./run_score_all.sh background --n 1           # forwarded args after the mode
```

Runtime artifacts (`logs/`, `score_*.json`, `tournament_*all*.json`) are gitignored.

## Testing

Use the project `.venv` from the repo root:

```powershell
.venv\Scripts\python -m pytest tests/test_test_agents_v2.py -v
.venv\Scripts\python -m pytest tests -v
```

Direct script workflows remain supported:

```powershell
.venv\Scripts\python test_agents_v2\watch.py starter noop --players 2 --policy-mode deterministic --seed 0
.venv\Scripts\python test_agents_v2\run_match.py starter noop --players 2 --policy-mode deterministic --n 1
.venv\Scripts\python test_agents_v2\tournament.py starter noop --players 2 --policy-mode deterministic --n 1
```

## Notes

- `test_agents_v2` is additive; `test_agents_v1` remains unchanged.
- Raw `.zip` checkpoints are packaged lazily through `submissions/package.py` and cached under `test_agents_v2\.package_cache\`.
- Runtime match execution does not import or call `orbit_wars_rs`.
