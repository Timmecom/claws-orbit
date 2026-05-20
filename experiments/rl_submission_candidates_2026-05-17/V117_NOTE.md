# v117_submission.zip — aux-imitation experiment candidate

`v117_submission.zip` packages the policy weights from
`aux_imit_full_v117.zip` (gen 17 of the 2026-05-19 aux-imitation run, job 4860)
into the standard `smoke9 (2)` submission structure (main.py + envs + sb4),
with only `policy.pth` swapped. Architecture is identical to smoke9 (2)
(106 matching state-dict keys, loads with `strict=True`).

## Experiment

- Method: PPO + auxiliary imitation loss (soft distillation) from top-10
  Kaggle players' 4p winning replays (Vadasz / bowwowforeach / Erfan / kovi),
  31,845 (obs, action) samples. aux_weight 0.1 → 0.0 anneal, 150M steps,
  base = `smoke10a__23.zip` (== `smoke9 (2)`).
- Code: `python_version/ppo_with_aux_imitation.py`.

## Evaluation verdict — does NOT beat smoke9 (2)

Two-stage tournament on the pure-Python (Kaggle-engine) arena vs baseline
`smoke9 (2)`:

| agent | 4p FFA 1st-place rate (160 games) | 1v1 win rate (200 games) |
|---|---|---|
| **smoke9 (2) baseline** | **50.0%** | **55.5%** |
| v117 (best new gen) | 33.1% | 51.0% |

v117 was the strongest of all 30 gens but still loses to smoke9 (2) on both
axes. Kept as the least-degraded artifact of the experiment for reference; it
is **not a recommended submission over smoke9 (2)**.

Full failure analysis: `runs/FAILED_APPROACHES.md` (2026-05-20 entry).
Raw results: `runs/screen_tournament_results.json`,
`runs/stage2_tournament_results.json` (in the orbit-workspace umbrella repo).
