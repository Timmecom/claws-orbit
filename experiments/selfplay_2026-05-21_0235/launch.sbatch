#!/bin/bash
#SBATCH --job-name=selfplay
#SBATCH --reservation=1292
#SBATCH --partition=A100.80gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --time=30:00:00
#SBATCH --output=/home/st6324034/orbit/claws-orbit/experiments/selfplay_2026-05-21_0235/training.log
#SBATCH --error=/home/st6324034/orbit/claws-orbit/experiments/selfplay_2026-05-21_0235/training.err
set -euo pipefail
cd /home/st6324034/orbit/claws-orbit
source .venv/bin/activate
# BOLD lever #1: real fictitious self-play. The learner now trains against its
# OWN improving snapshots (latest 0.25 + recent-k 0.30) plus smoke/rule anchors
# (0.45) to prevent drift. This breaks the frozen-pool ceiling. Isolated change:
# NO shaping, default ent_coef, so the self-play effect is cleanly attributable.
exec python -u scripts/train_with_wandb.py \
    --wandb-project orbit-rl-selfplay \
    --wandb-run-name selfplay_v1 \
    --wandb-tags selfplay fsp-with-anchors smoke9-base no-bc no-shaping \
    -- \
    --run-name selfplay_v1 \
    --load-model /home/st6324034/orbit/claws-orbit/checkpoints_for_training/smoke10a__23.zip \
    --no-compile-policy \
    --enable-selfplay \
    --save-dir /home/st6324034/orbit/claws-orbit/experiments/selfplay_2026-05-21_0235/checkpoints \
    --log-dir /home/st6324034/orbit/claws-orbit/experiments/selfplay_2026-05-21_0235/tb_logs
