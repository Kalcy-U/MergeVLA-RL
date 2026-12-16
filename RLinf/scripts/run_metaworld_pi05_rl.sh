#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_ROOT="$(dirname "${REPO_ROOT}")"
SCRIPT_PATH="${REPO_ROOT}/scripts/$(basename "${BASH_SOURCE[0]}")"
VENV_PATH="${VENV_PATH:-$([[ -x /opt/venv/openpi/bin/python ]] && echo /opt/venv/openpi || echo "${REPO_ROOT}/.venv-openpi-metaworld")}"
MODEL_PATH="${MODEL_PATH:-${WORKSPACE_ROOT}/outputs/openpi_sft/fewshot_unifiednorm/checkpoints/pi05_metaworld_fewshot_unifiednorm_224/pi05_metaworld_fewshot_unifiednorm_224/6000}"
TIMESTAMP="${TIMESTAMP:-$(date +'%Y%m%d-%H%M%S')}"
RUN_NAME="${RUN_NAME:-metaworld_pi05_fewshot5_ppo}"
LOG_DIR="${LOG_DIR:-${WORKSPACE_ROOT}/outputlogs/${TIMESTAMP}-${RUN_NAME}}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/train.log}"
PID_FILE="${PID_FILE:-${LOG_DIR}/train.pid}"
DETACH="${DETACH:-1}"

TRAIN_ENVS="${TRAIN_ENVS:-64}"
EVAL_ENVS="${EVAL_ENVS:-100}"
ROLLOUT_EPOCH="${ROLLOUT_EPOCH:-8}"
EVAL_ROLLOUT_EPOCH="${EVAL_ROLLOUT_EPOCH:-1}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-128}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-32}"
MAX_EPOCHS="${MAX_EPOCHS:-100}"
SAVE_INTERVAL="${SAVE_INTERVAL:-30}"
VAL_CHECK_INTERVAL="${VAL_CHECK_INTERVAL:-30}"
NUM_ACTION_CHUNKS="${NUM_ACTION_CHUNKS:-20}"
MAX_EPISODE_STEPS="${MAX_EPISODE_STEPS:-100}"

[[ -x "${VENV_PATH}/bin/python" ]] || { echo "Python environment not found: ${VENV_PATH}" >&2; exit 1; }
[[ -f "${MODEL_PATH}/model.safetensors" ]] || { echo "Model not found: ${MODEL_PATH}/model.safetensors" >&2; exit 1; }
[[ -f "${MODEL_PATH}/assets/metaworld_pi05_tasklist_50eps_224/norm_stats.json" ]] || {
  echo "Unified normalization statistics not found: ${MODEL_PATH}" >&2
  exit 1
}
if (( MAX_EPISODE_STEPS % NUM_ACTION_CHUNKS != 0 )); then
  echo "MAX_EPISODE_STEPS must be divisible by NUM_ACTION_CHUNKS" >&2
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
    TIMESTAMP="${TIMESTAMP}" \
    RUN_NAME="${RUN_NAME}" \
    LOG_DIR="${LOG_DIR}" \
    LOG_FILE="${LOG_FILE}" \
    PID_FILE="${PID_FILE}" \
    TRAIN_ENVS="${TRAIN_ENVS}" \
    EVAL_ENVS="${EVAL_ENVS}" \
    ROLLOUT_EPOCH="${ROLLOUT_EPOCH}" \
    EVAL_ROLLOUT_EPOCH="${EVAL_ROLLOUT_EPOCH}" \
    GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE}" \
    MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE}" \
    MAX_EPOCHS="${MAX_EPOCHS}" \
    SAVE_INTERVAL="${SAVE_INTERVAL}" \
    VAL_CHECK_INTERVAL="${VAL_CHECK_INTERVAL}" \
    NUM_ACTION_CHUNKS="${NUM_ACTION_CHUNKS}" \
    MAX_EPISODE_STEPS="${MAX_EPISODE_STEPS}" \
    "${SCRIPT_PATH}" "$@" \
    > "${LOG_FILE}" 2>&1 < /dev/null &
  pid="$!"
  echo "${pid}" > "${PID_FILE}"
  echo "Started MetaWorld pi05 PPO."
  echo "PID: ${pid}"
  echo "Log: ${LOG_FILE}"
  echo "PID file: ${PID_FILE}"
  echo "Run directory: ${LOG_DIR}"
  exit 0
fi

source "${VENV_PATH}/bin/activate"
echo "model_path=${MODEL_PATH}"
echo "log_dir=${LOG_DIR}"
echo "num_action_chunks=${NUM_ACTION_CHUNKS}"
echo "train_envs=${TRAIN_ENVS} rollout_epoch=${ROLLOUT_EPOCH}"
export EMBODIED_PATH="${REPO_ROOT}/examples/embodiment"
export REPO_PATH="${REPO_ROOT}"
export PYTHONPATH="${REPO_PATH}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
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
export WANDB_MODE="${WANDB_MODE:-offline}"
mkdir -p "${MPLCONFIGDIR}"

cd "${REPO_ROOT}"
exec python examples/embodiment/train_embodied_agent.py \
  --config-path "${EMBODIED_PATH}/config" \
  --config-name metaworld_50_ppo_openpi_pi05 \
  runner.logger.log_path="${LOG_DIR}" \
  runner.max_epochs="${MAX_EPOCHS}" \
  runner.save_interval="${SAVE_INTERVAL}" \
  runner.val_check_interval="${VAL_CHECK_INTERVAL}" \
  env.train.task_suite_name=metaworld_fewshot5 \
  env.eval.task_suite_name=metaworld_fewshot5 \
  env.train.total_num_envs="${TRAIN_ENVS}" \
  env.eval.total_num_envs="${EVAL_ENVS}" \
  env.train.max_episode_steps="${MAX_EPISODE_STEPS}" \
  env.train.max_steps_per_rollout_epoch="${MAX_EPISODE_STEPS}" \
  env.eval.max_episode_steps="${MAX_EPISODE_STEPS}" \
  env.eval.max_steps_per_rollout_epoch="${MAX_EPISODE_STEPS}" \
  env.train.video_cfg.save_video=False \
  env.eval.video_cfg.save_video=False \
  algorithm.rollout_epoch="${ROLLOUT_EPOCH}" \
  algorithm.eval_rollout_epoch="${EVAL_ROLLOUT_EPOCH}" \
  actor.global_batch_size="${GLOBAL_BATCH_SIZE}" \
  actor.micro_batch_size="${MICRO_BATCH_SIZE}" \
  actor.model.model_path="${MODEL_PATH}" \
  actor.model.num_action_chunks="${NUM_ACTION_CHUNKS}" \
  actor.model.openpi.config_name=pi05_metaworld_tasklist_224_sft \
  actor.model.openpi.action_chunk="${NUM_ACTION_CHUNKS}" \
  rollout.model.model_path="${MODEL_PATH}" \
  rollout.unnorm_key=metaworld_pi05_tasklist_50eps_224 \
  +actor.fsdp_config.checkpoint_format=local_shard \
  +actor.fsdp_config.save_full_model_weights=False \
  "$@"
