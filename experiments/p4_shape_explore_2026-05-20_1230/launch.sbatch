#!/bin/bash
#SBATCH --job-name=p4_shape_exp
#SBATCH --reservation=1292
#SBATCH --partition=A100.80gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --time=30:00:00
#SBATCH --output=/home/st6324034/orbit/claws-orbit/experiments/p4_shape_explore_2026-05-20_1230/training.log
#SBATCH --error=/home/st6324034/orbit/claws-orbit/experiments/p4_shape_explore_2026-05-20_1230/training.err
set -euo pipefail
cd /home/st6324034/orbit/claws-orbit
source .venv/bin/activate
# 4p-targeted recipe (reward-path only; NO behavior cloning):
#   Idea 1 (sustained shaping): margin-vs-strongest-opponent potential kept
#     alive (0.5 -> 0.15) instead of annealed to 0 (v3 annealed to 0 and did
#     not beat smoke9(2)). The Rust potential is 1st-place oriented.
#   Idea 3 (4p exploration): ent_coef raised to 0.02 in 4p (FFA) phases only;
#     1v1 phases stay at their declared 0.007 so 1v1 skill is preserved.
exec python -u scripts/train_with_wandb.py \
    --wandb-project orbit-rl-p4-shape-explore \
    --wandb-run-name p4_shape_explore_v1 \
    --wandb-tags p4-focus reward-shaping ent-coef-4p smoke9-base no-bc \
    -- \
    --run-name p4_shape_explore_v1 \
    --load-model /home/st6324034/orbit/claws-orbit/checkpoints_for_training/smoke10a__23.zip \
    --no-compile-policy \
    --shaping-init 0.5 \
    --shaping-final 0.15 \
    --ent-coef-4p 0.02 \
    --save-dir /home/st6324034/orbit/claws-orbit/experiments/p4_shape_explore_2026-05-20_1230/checkpoints \
    --log-dir /home/st6324034/orbit/claws-orbit/experiments/p4_shape_explore_2026-05-20_1230/tb_logs
