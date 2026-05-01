#!/usr/bin/env bash
# Default A100 training launcher.
#
# Uses train_self_play_a100.py defaults (num-envs / num-players / total-timesteps
# / batch-size / learning-rate are intentionally NOT overridden — the A100
# script has tuned defaults).
#
# Override the run name / GPU / save dir via env vars or by editing this file.

set -euo pipefail

REPO_ROOT="/home/st6324034/orbit/claws-orbit"
RUN_NAME="${RUN_NAME:-run_v2}"
EXPDIR="${EXPDIR:-${REPO_ROOT}/experiments/${RUN_NAME}_$(date +%Y-%m-%d)}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"

mkdir -p "${EXPDIR}/checkpoints" "${EXPDIR}/tb_logs"

cd "${REPO_ROOT}"

# Linux load-model path override: a100.py default uses a Windows backslash
# (`checkpoints_for_training\smoke5__26.zip`) which fails on Linux. Pass the
# same checkpoint with a forward slash. Set LOAD_MODEL="" to start from scratch.
LOAD_MODEL="${LOAD_MODEL:-checkpoints_for_training/smoke5__26.zip}"

LOAD_MODEL_ARGS=()
if [[ -n "${LOAD_MODEL}" ]]; then
    LOAD_MODEL_ARGS=(--load-model "${LOAD_MODEL}")
fi

CUDA_VISIBLE_DEVICES="${GPU}" nohup .venv/bin/python -u \
    scripts/train_with_wandb.py \
        --wandb-run-name "${RUN_NAME}" \
        -- \
        --run-name "${RUN_NAME}" \
        --no-compile-policy \
        "${LOAD_MODEL_ARGS[@]}" \
        --save-dir "${EXPDIR}/checkpoints" \
        --log-dir "${EXPDIR}/tb_logs" \
    > "${EXPDIR}/training.log" 2>&1 &

PID=$!
echo "${PID}" > "${EXPDIR}/training.pid"

echo "training launched"
echo "  pid    : ${PID}"
echo "  expdir : ${EXPDIR}"
echo "  gpu    : ${GPU}"
echo "  log    : tail -f ${EXPDIR}/training.log"
echo "  stop   : kill \$(cat ${EXPDIR}/training.pid)"
