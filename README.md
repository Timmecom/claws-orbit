# Claws Orbit: Orbit Wars solution (full history)

Team Claws' working repository for the Kaggle **Orbit Wars** simulation competition, kept public with its complete commit history.
We finished **145th of 4,729 teams** (silver medal, top 3%).

**Team:** Timme (team lead), kyomu, Ryuhki Kimura and hwe owe.

- **Solution writeup:** [review/claws_orbit_solution_writeup.md](review/claws_orbit_solution_writeup.md)
- **Comparisons with top solutions:** [Ender](review/ender_solution_review.md), [FLG](review/flg_solution_review.md)
- **Cleaned version of this code:** [Timmecom/orbit-wars-cleaned](https://github.com/Timmecom/orbit-wars-cleaned) is the tidy, easier-to-read copy. This repository is the original, with every experiment, branch and dead end along the way.

## How the agent works

The final submission is [`submissions/final_1.tar.gz`](submissions/). At each turn it:

1. **Proposes** candidate launches with a V3.1 planet-centric transformer policy, with separate weights for 2-player and 4-player games.
2. **Adds** candidates from rule agents, mainly producer-style ones.
3. **Rolls out** each candidate for 15 ticks in the Rust engine against a `producer_conservative` opponent.
4. **Picks** the best one with a calibrated logistic evaluator (`heuristic_profile.json`).

The policy was trained by behavior cloning from replays, then PPO self-play with a state curriculum and episode-horizon windows. The writeup explains each step and what we would change.

## Repository layout

| Path | What's in it |
|---|---|
| `src/` | Rust/PyO3 game engine: step loop, planet and comet generation, evaluator, MCTS, rule agents |
| `python_version/` | Reference Python environment, observation/action contract, training scripts (BC, PPO self-play, curriculum), offline replay pipeline |
| `tests/` | Parity suite: Rust vs Python dynamics, observation and action parity, packaging smoke tests |
| `submissions/` | Packaging templates and the Kaggle submission tarballs, including `final_1.tar.gz` |
| `test_agents_v1/` | Rust-backed tournament arena with ranked rounds and a Kaggle-script adapter |
| `test_agents_v2/` | Pure-Python arena, human-play server and interactive viewer |
| `clawser/` | Replay analysis service: derived metrics, board fingerprinting, model inspection |
| `board_analysis/` | Board clustering models and profiles |
| `rule-agents/` | Rule-based agents used as opponents and candidate generators |
| `checkpoints_for_training/`, `experiments/` | Training checkpoints and experiment runs |
| `review/` | Solution writeup and reviews of other top solutions |
| `tools/`, `scripts/`, `bench_results/` | Benchmarks, cost-table tooling and evaluation results |

Planning notes from the competition sit at the top level (`TUNING.md`, `OPTIMIZING.md`, `ADVANCED_EVALUATION_PLAN.md`, `STATE_SET_CURRICULUM_PLAN.md`, `ISSUES.md` and others).

## Quickstart

Requires a Rust toolchain (1.70+) and Python 3.8 to 3.13.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: source .venv/Scripts/activate
pip install maturin numpy pytest
maturin develop --release
python -c "import orbit_wars_rs; print(orbit_wars_rs.OBS_DIM, orbit_wars_rs.ACTION_DIM)"   # prints 2929 132
python -m pytest tests -q
```

`requirements.txt` is the full training environment and is much larger than the engine needs.

## More detail

- [ENVIRONMENT.md](ENVIRONMENT.md): the Rust environment's API, the training observation/action contract, and test coverage.
- [review/claws_orbit_solution_writeup.md](review/claws_orbit_solution_writeup.md): the full story of the solution.
