#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_ROOT="$(dirname "$REPO_ROOT")"
SCRIPT_PATH="$REPO_ROOT/scripts/$(basename "${BASH_SOURCE[0]}")"
VENV_PATH="${VENV_PATH:-/opt/venv/openpi}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to a pi05 LIBERO-10 checkpoint}"
LIBERO_SOURCE_ROOT="${LIBERO_SOURCE_ROOT:-/workspace/openpi/third_party/libero}"
TIMESTAMP="${TIMESTAMP:-$(date +'%Y%m%d-%H%M%S')}"
RUN_NAME="${RUN_NAME:-libero10_pi05_ppo}"
LOG_DIR="${LOG_DIR:-$WORKSPACE_ROOT/outputlogs/$TIMESTAMP-$RUN_NAME}"
LOG_FILE="${LOG_FILE:-$LOG_DIR/train.log}"
PID_FILE="${PID_FILE:-$LOG_DIR/train.pid}"
DETACH="${DETACH:-1}"

[[ -x "$VENV_PATH/bin/python" ]] || { echo "Python environment not found: $VENV_PATH" >&2; exit 1; }
[[ -f "$MODEL_PATH/model.safetensors" ]] || { echo "Model not found: $MODEL_PATH/model.safetensors" >&2; exit 1; }
[[ -d "$LIBERO_SOURCE_ROOT/libero" ]] || { echo "LIBERO source not found: $LIBERO_SOURCE_ROOT" >&2; exit 1; }
mkdir -p "$LOG_DIR"

if [[ "$DETACH" == 1 && "${RLINF_BACKGROUND_INNER:-0}" != 1 ]]; then
  setsid nohup env RLINF_BACKGROUND_INNER=1 DETACH=0 PYTHONUNBUFFERED=1 \
    VENV_PATH="$VENV_PATH" MODEL_PATH="$MODEL_PATH" LIBERO_SOURCE_ROOT="$LIBERO_SOURCE_ROOT" \
    TIMESTAMP="$TIMESTAMP" RUN_NAME="$RUN_NAME" LOG_DIR="$LOG_DIR" LOG_FILE="$LOG_FILE" PID_FILE="$PID_FILE" \
    "$SCRIPT_PATH" "$@" > "$LOG_FILE" 2>&1 < /dev/null &
  pid=$!
  echo "$pid" > "$PID_FILE"
  echo "Started LIBERO-10 pi05 PPO. PID: $pid"
  echo "Log: $LOG_FILE"
  exit 0
fi

source "$VENV_PATH/bin/activate"
export EMBODIED_PATH="$REPO_ROOT/examples/embodiment"
export REPO_PATH="$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:$LIBERO_SOURCE_ROOT:${PYTHONPATH:-}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_SKIP_INTRA_CHUNK_RENDER=1
export HF_HOME="${HF_HOME:-$WORKSPACE_ROOT/hf_cache}"
export LIBERO_HOME="${LIBERO_HOME:-$HOME/.libero}"
export HYDRA_FULL_ERROR=1 RAY_memory_usage_threshold="${RAY_memory_usage_threshold:-0.99}"

cd "$REPO_ROOT"
exec python examples/embodiment/train_embodied_agent.py \
  --config-path "$EMBODIED_PATH/config" \
  --config-name libero_10_ppo_openpi_pi05 \
  runner.logger.log_path="$LOG_DIR" \
  actor.model.model_path="$MODEL_PATH" \
  rollout.model.model_path="$MODEL_PATH" \
  actor.model.openpi.config_name=pi05_libero_10tasks_30eps_224_sft \
  rollout.unnorm_key=libero_10tasks_30eps_224 \
  env.train.video_cfg.save_video=False \
  env.eval.video_cfg.save_video=False \
  "$@"
