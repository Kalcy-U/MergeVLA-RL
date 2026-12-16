#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_ROOT="$(dirname "${REPO_ROOT}")"
SCRIPT_PATH="${REPO_ROOT}/scripts/$(basename "${BASH_SOURCE[0]}")"
VENV_PATH="${VENV_PATH:-$([[ -x /opt/venv/openpi/bin/python ]] && echo /opt/venv/openpi || echo "${REPO_ROOT}/.venv-openpi-metaworld")}"
MODEL_PATH="${MODEL_PATH:-${CHECKPOINT_DIR:-${WORKSPACE_ROOT}/outputs/openpi_sft/fewshot_unifiednorm/checkpoints/pi05_metaworld_fewshot_unifiednorm_224/pi05_metaworld_fewshot_unifiednorm_224/6000}}"
LOG_ROOT="${LOG_ROOT:-${WORKSPACE_ROOT}/outputlogs}"
RUN_NAME="${RUN_NAME:-metaworld_50_pi05_sft_rlinf_eval}"
TIMESTAMP="${TIMESTAMP:-$(date +'%Y%m%d-%H%M%S')}"
LOG_DIR="${LOG_DIR:-${LOG_ROOT}/${TIMESTAMP}-${RUN_NAME}}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/eval_embodiment.log}"
PID_FILE="${PID_FILE:-${LOG_DIR}/eval.pid}"
DETACH="${DETACH:-1}"

# General RLinf MetaWorld pi05 evaluation entry point.

[[ -x "${VENV_PATH}/bin/python" ]] || { echo "Python environment not found: ${VENV_PATH}" >&2; exit 1; }
[[ -f "${MODEL_PATH}/model.safetensors" ]] || { echo "Model not found: ${MODEL_PATH}/model.safetensors" >&2; exit 1; }
[[ -f "${MODEL_PATH}/assets/metaworld_pi05_tasklist_50eps_224/norm_stats.json" ]] || {
  echo "Unified normalization statistics not found: ${MODEL_PATH}" >&2
  exit 1
}

TASK_SUITE_NAME="${TASK_SUITE_NAME:-metaworld_50}"
if [[ "${TASK_SUITE_NAME}" == "metaworld_fewshot5" ]]; then
  EVAL_NUM_ENVS="${EVAL_NUM_ENVS:-100}"
  EVAL_ROLLOUT_EPOCH="${EVAL_ROLLOUT_EPOCH:-1}"
else
  EVAL_NUM_ENVS="${EVAL_NUM_ENVS:-50}"
  EVAL_ROLLOUT_EPOCH="${EVAL_ROLLOUT_EPOCH:-10}"
fi
ENV_SEED="${ENV_SEED:-0}"
NUM_ACTION_CHUNKS="${NUM_ACTION_CHUNKS:-20}"
OPENPI_ACTION_CHUNK="${OPENPI_ACTION_CHUNK:-${NUM_ACTION_CHUNKS}}"

if (( 100 % NUM_ACTION_CHUNKS != 0 )); then
  echo "NUM_ACTION_CHUNKS must divide 100; got ${NUM_ACTION_CHUNKS}" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}"
if [[ "${DETACH}" == "1" && "${RLINF_BACKGROUND_INNER:-0}" != "1" ]]; then
  cd "${WORKSPACE_ROOT}"
  setsid nohup env \
    RLINF_BACKGROUND_INNER=1 \
    DETACH=0 \
    PYTHONUNBUFFERED=1 \
    VENV_PATH="${VENV_PATH}" \
    MODEL_PATH="${MODEL_PATH}" \
    LOG_ROOT="${LOG_ROOT}" \
    RUN_NAME="${RUN_NAME}" \
    TIMESTAMP="${TIMESTAMP}" \
    LOG_DIR="${LOG_DIR}" \
    LOG_FILE="${LOG_FILE}" \
    PID_FILE="${PID_FILE}" \
    TASK_SUITE_NAME="${TASK_SUITE_NAME}" \
    EVAL_NUM_ENVS="${EVAL_NUM_ENVS}" \
    EVAL_ROLLOUT_EPOCH="${EVAL_ROLLOUT_EPOCH}" \
    ENV_SEED="${ENV_SEED}" \
    NUM_ACTION_CHUNKS="${NUM_ACTION_CHUNKS}" \
    OPENPI_ACTION_CHUNK="${OPENPI_ACTION_CHUNK}" \
    "${SCRIPT_PATH}" "$@" \
    > "${LOG_FILE}" 2>&1 < /dev/null &
  pid="$!"
  echo "${pid}" > "${PID_FILE}"
  echo "Started MetaWorld pi05 evaluation."
  echo "PID: ${pid}"
  echo "Log: ${LOG_FILE}"
  echo "PID file: ${PID_FILE}"
  echo "Run directory: ${LOG_DIR}"
  exit 0
fi

source "${VENV_PATH}/bin/activate"
export EMBODIED_PATH="${REPO_ROOT}/examples/embodiment"
export REPO_PATH="${REPO_ROOT}"
export PYTHONPATH="${REPO_PATH}:${PYTHONPATH:-}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export HF_HOME="${HF_HOME:-${WORKSPACE_ROOT}/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/huggingface/hub}"
export HYDRA_FULL_ERROR=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-${REPO_ROOT}/.cache/matplotlib}"
export RAY_memory_usage_threshold="${RAY_memory_usage_threshold:-0.99}"
mkdir -p "${MPLCONFIGDIR}"
cd "${REPO_ROOT}"

echo "model_path=${MODEL_PATH}"
echo "log_dir=${LOG_DIR}"
echo "num_action_chunks=${NUM_ACTION_CHUNKS}"
echo "openpi_action_chunk=${OPENPI_ACTION_CHUNK}"
echo "task_suite_name=${TASK_SUITE_NAME}"
echo "env_seed=${ENV_SEED}"

python examples/embodiment/eval_embodied_agent.py \
  --config-path "${EMBODIED_PATH}/config" \
  --config-name metaworld_50_ppo_openpi_pi05 \
  runner.logger.log_path="${LOG_DIR}" \
  actor.model.model_path="${MODEL_PATH}" \
  actor.model.num_action_chunks="${NUM_ACTION_CHUNKS}" \
  actor.model.openpi.config_name=pi05_metaworld_tasklist_224_sft \
  actor.model.openpi.action_chunk="${OPENPI_ACTION_CHUNK}" \
  rollout.model.model_path="${MODEL_PATH}" \
  rollout.unnorm_key=metaworld_pi05_tasklist_50eps_224 \
  env.eval.task_suite_name="${TASK_SUITE_NAME}" \
  env.eval.seed="${ENV_SEED}" \
  env.eval.total_num_envs="${EVAL_NUM_ENVS}" \
  env.eval.use_fixed_reset_state_ids=True \
  env.eval.video_cfg.save_video="${SAVE_VIDEO:-False}" \
  algorithm.eval_rollout_epoch="${EVAL_ROLLOUT_EPOCH}" \
  algorithm.sampling_params.do_sample=False \
  algorithm.sampling_params.temperature_eval=0.0 \
  "$@"
