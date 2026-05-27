#!/usr/bin/env bash
# V3 A100 training launcher.
#
# Routes through train_with_wandb.py → train_v3_a100.py.
# All V3 defaults (batch-size, n-steps, n-epochs, num-envs) are baked into
# train_v3_a100.py; this script only overrides paths and the run name.
#
# Override via env vars:
#   RUN_NAME        — wandb + checkpoint run name   (default: stoke_testing_2_)
#   LOAD_MODEL      — path to seed checkpoint        (default: resumes from gen 30)
#   START_GEN       — generation to resume from       (default: 31)
#   CUDA_VISIBLE_DEVICES — GPU index                 (default: 0)

set -euo pipefail

REPO_ROOT="/home/st6324034/orbit/claws-orbit"
RUN_NAME="${RUN_NAME:-stoke_testing_2_}"
EXPDIR="${EXPDIR:-${REPO_ROOT}/experiments/run_v3_2026-05-27}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"
START_GEN="${START_GEN:-31}"
LOAD_MODEL="${LOAD_MODEL:-${EXPDIR}/checkpoints/stoke_testing_2_30.zip}"

mkdir -p "${EXPDIR}/checkpoints" "${EXPDIR}/tb_logs"

cd "${REPO_ROOT}"

LOAD_MODEL_ARGS=()
if [[ -n "${LOAD_MODEL}" ]]; then
    LOAD_MODEL_ARGS=(--load-model "${LOAD_MODEL}")
fi

CUDA_VISIBLE_DEVICES="${GPU}" nohup .venv/bin/python -u \
    python_version/train_with_wandb.py \
        --wandb-run-name "${RUN_NAME}" \
        -- \
        --run-name "${RUN_NAME}" \
        "${LOAD_MODEL_ARGS[@]}" \
        --start-gen "${START_GEN}" \
        --save-dir "${EXPDIR}/checkpoints" \
        --log-dir "${EXPDIR}/tb_logs" \
    > "${EXPDIR}/training.log" 2>&1 &

PID=$!
echo "${PID}" > "${EXPDIR}/training.pid"

echo "training launched"
echo "  pid    : ${PID}"
echo "  expdir : ${EXPDIR}"
echo "  gpu    : ${GPU}"
echo "  run    : ${RUN_NAME}"
echo "  resume : gen ${START_GEN} from ${LOAD_MODEL}"
echo "  log    : tail -f ${EXPDIR}/training.log"
echo "  stop   : kill \$(cat ${EXPDIR}/training.pid)"
