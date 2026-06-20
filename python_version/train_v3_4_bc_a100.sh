#!/usr/bin/env bash
# V3 4BC A100 training launcher.
#
# Routes through train_with_wandb_4bc_a100.py -> train_v3_4_bc_a100.py.
# The training script is cloned from train_v3_4_bc.py and keeps its training
# defaults; this launcher only sets the A100/server paths and W&B run.
#
# Override via env vars:
#   RUN_NAME             - wandb + checkpoint run name
#   LOAD_MODEL           - optional seed checkpoint path
#   START_GEN            - generation to resume from
#   STATE_CURRICULUM     - 1 enables --state-curriculum, 0 disables it
#   STATE_CURRICULUM_FRAC - state curriculum fraction
#   EPISODE_HORIZON_MIN  - minimum sampled episode horizon
#   EPISODE_HORIZON_MAX  - maximum sampled episode horizon
#   EPISODE_HORIZON_FULL_PROB - full-horizon probability
#   CUDA_VISIBLE_DEVICES - GPU index
#   EXPDIR               - experiment directory
#   REPO_ROOT            - repository path on the A100 host

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/home/st6324034/orbit/claws-orbit}"
RUN_NAME="${RUN_NAME:-state_curri_3_early120_a100_}"
EXPDIR="${EXPDIR:-${REPO_ROOT}/experiments/run_v3_4_bc_a100}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"
START_GEN="${START_GEN:-0}"
LOAD_MODEL="${LOAD_MODEL:-${REPO_ROOT}/checkpoints_for_training/state_curri_3_early120_ckpt_gen6_35997696_steps.zip}"
STATE_CURRICULUM="${STATE_CURRICULUM:-1}"
STATE_CURRICULUM_FRAC="${STATE_CURRICULUM_FRAC:-0.05}"
EPISODE_HORIZON_MIN="${EPISODE_HORIZON_MIN:-150}"
EPISODE_HORIZON_MAX="${EPISODE_HORIZON_MAX:-200}"
EPISODE_HORIZON_FULL_PROB="${EPISODE_HORIZON_FULL_PROB:-0.2}"

mkdir -p "${EXPDIR}/checkpoints" "${EXPDIR}/tb_logs"

cd "${REPO_ROOT}"

LOAD_MODEL_ARGS=()
if [[ -n "${LOAD_MODEL}" ]]; then
    LOAD_MODEL_ARGS=(--load-model "${LOAD_MODEL}")
fi

STATE_CURRICULUM_ARGS=()
if [[ "${STATE_CURRICULUM}" != "0" ]]; then
    STATE_CURRICULUM_ARGS=(--state-curriculum --state-curriculum-frac "${STATE_CURRICULUM_FRAC}")
fi

CUDA_VISIBLE_DEVICES="${GPU}" nohup .venv/bin/python -u \
    python_version/train_with_wandb_4bc_a100.py \
        --wandb-run-name "${RUN_NAME}" \
        -- \
        --run-name "${RUN_NAME}" \
        "${LOAD_MODEL_ARGS[@]}" \
        --start-gen "${START_GEN}" \
        --save-dir "${EXPDIR}/checkpoints" \
        --log-dir "${EXPDIR}/tb_logs" \
        --episode-horizon-min "${EPISODE_HORIZON_MIN}" \
        --episode-horizon-max "${EPISODE_HORIZON_MAX}" \
        --episode-horizon-full-prob "${EPISODE_HORIZON_FULL_PROB}" \
        --horizon-terminal-evaluator heu \
        "${STATE_CURRICULUM_ARGS[@]}" \
    > "${EXPDIR}/training.log" 2>&1 &

PID=$!
echo "${PID}" > "${EXPDIR}/training.pid"

echo "training launched"
echo "  pid    : ${PID}"
echo "  expdir : ${EXPDIR}"
echo "  gpu    : ${GPU}"
echo "  run    : ${RUN_NAME}"
echo "  start  : gen ${START_GEN}"
echo "  load   : ${LOAD_MODEL:-<none>}"
echo "  horizon: ${EPISODE_HORIZON_MIN}-${EPISODE_HORIZON_MAX}, full_prob=${EPISODE_HORIZON_FULL_PROB}"
echo "  states : ${STATE_CURRICULUM} frac=${STATE_CURRICULUM_FRAC}"
echo "  log    : tail -f ${EXPDIR}/training.log"
echo "  stop   : kill \$(cat ${EXPDIR}/training.pid)"
