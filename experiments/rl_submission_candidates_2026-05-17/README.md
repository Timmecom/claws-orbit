# RL Submission Candidates — a100_shaping_v3 (job 4848)

Curated SB3 checkpoints from the 2026-05-17 a100_shaping_v3 training run.
Each is the final checkpoint of the indicated generation. Use these as
`--load-model` for further PPO continuation, gauntlet evaluation, or
packaging into submission archives.

## Files

| File | gen | Best internal metric (vs training opp pool) | shaping beta at save | Phase just trained |
|---|---|---|---|---|
| `a100_shaping_v3ckpt_gen1_4999680_steps.zip` | 1 | 4p succ_last 0.590 (peak) | 0.290 | Phase 2 — Division 1 - 4p |
| `a100_shaping_v3ckpt_gen9_4999680_steps.zip` | 9 | 1v1 (Div 2) succ 0.900 | 0.207 | Phase 2 — Division 2 - 2p |
| `a100_shaping_v3ckpt_gen12_4999680_steps.zip` | 12 | 1v1 succ_last 0.910 (peak) | 0.176 | Phase 1 — Division 1 - 2p |
| `a100_shaping_v3ckpt_gen13_4999680_steps.zip` | 13 | 4p succ_avg 0.522 (peak avg) | 0.166 | Phase 2 — Division 1 - 4p |
| `a100_shaping_v3ckpt_gen18_4999680_steps.zip` | 18 | 1v1 succ 0.81 + low shaping | 0.114 | Phase 1 — Division 1 - 2p |

Each ckpt has a companion `.meta.json` with run/gen/phase metadata.

## Source training run

- Base model: `checkpoints_for_training/smoke10a__23.zip` (== `smoke9 (2)`)
- Pipeline: `train_self_play_a100.py` + `scripts/train_with_wandb.py`
- Innovation: reward shaping anneal (`set_shaping_scale`), beta 0.3 → 0.0 linear over 30 gens
- Opponent pool: 13 RL ckpts (smoke2/3/4/5 series + smoke9 + smoke10a) + 6 rule opps
- Hyperparameters: lr=1.5e-4, clip=0.15, ent=0.007, target_kl=0.01, batch=32768, n_envs=768
- Each gen = 5,000,000 env-steps; checkpoint saved every 500K steps (10 ckpts/gen)
- Job stopped at gen ~22/29 due to plateau in internal metrics

## Caveats

- **Internal metrics are vs the training opponent pool** (which includes weaker
  older checkpoints), NOT direct head-to-head with `smoke9 (2)`.
- BEFORE submitting to Kaggle, run a seeded gauntlet vs `smoke9 (2)` and adopt
  only those whose 1st-place rate exceeds `smoke9 (2)` at the CI lower bound.

## Reproducing a checkpoint

The original source ckpts are in
`experiments/a100_shaping_v3_2026-05-17_1523/checkpoints/`. Each checkpoint
in this folder is a direct copy.

## Packaging as submission

To produce a drop-in Kaggle submission archive from any ckpt here, swap its
`policy.pth` into the proven `smoke9 (2).zip` wrapper:

```bash
GEN=12
CKPT="experiments/rl_submission_candidates_2026-05-17/a100_shaping_v3ckpt_gen${GEN}_4999680_steps.zip"
SRC="/home/st6324034/orbit/smoke9 (2).zip"
WORK=/tmp/swap_gen${GEN}
rm -rf "$WORK" && mkdir -p "$WORK"
unzip -q "$SRC" -d "$WORK"
unzip -p "$CKPT" policy.pth > "$WORK/policy.pth"
cd "$WORK" && zip -r -q /tmp/smoke9_gen${GEN}.zip envs gymnasium sb4 main.py policy.pth
```

Pre-built submission archives are also available in `submission_candidates/`
at the repo root.
