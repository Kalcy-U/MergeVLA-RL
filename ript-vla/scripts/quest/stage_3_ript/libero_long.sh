#!/usr/bin/env bash
set -euo pipefail
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

NUM_PROCESSES="${1:-1}"
CHECKPOINT_PATH="${LIBERO_CHECKPOINT:-models/LIBERO_LONG_sft.pth}"
LIBERO_SOURCE_ROOT="${LIBERO_SOURCE_ROOT:?Set LIBERO_SOURCE_ROOT to the LIBERO repository root}"
PYTHON_BIN="${PYTHON:-python}"
LOG_DIR="${LOG_DIR:-outputlogs}"

if [[ ! -f "$CHECKPOINT_PATH" ]]; then
  echo "Missing LIBERO-LONG checkpoint: $CHECKPOINT_PATH" >&2
  exit 1
fi
if [[ ! -d "$LIBERO_SOURCE_ROOT/libero" ]]; then
  echo "Missing LIBERO source package: $LIBERO_SOURCE_ROOT" >&2
  exit 1
fi

mkdir -p "$LOG_DIR"
MASTER_PORT="$($PYTHON_BIN -c "import socket; s=socket.socket(); s.bind(('', 0)); print(s.getsockname()[1]); s.close()")"
LOG_FILE="${LOG_FILE:-$LOG_DIR/libero_long_$(date +%Y%m%d_%H%M%S).log}"

export NCCL_TIMEOUT="${NCCL_TIMEOUT:-108000}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYTHONPATH="$LIBERO_SOURCE_ROOT:${PYTHONPATH:-}"

torchrun --master_port="$MASTER_PORT" --nproc_per_node="$NUM_PROCESSES" train_ript.py --config-name=train_prior_rl.yaml \
  task=libero_long_rl \
  exp_name=quest_rl_long \
  variant_name="${VARIANT_NAME:-libero_long_ript}" \
  train_dataloader.batch_size="${TRAIN_BATCH_SIZE:-180}" \
  algo.rloo_batch_size="${RLOO_BATCH_SIZE:-8}" \
  algo.ppo_batch_size="${PPO_BATCH_SIZE:-2}" \
  algo.num_ppo_epochs="${PPO_EPOCHS:-20}" \
  rollout.rollouts_per_env="${ROLLOUTS_PER_ENV:-50}" \
  task.env_runner.num_parallel_envs="${PARALLEL_ENVS:-1}" \
  training.n_steps="${TRAINING_STEPS:-26}" \
  training.rollout_steps="${ROLLOUT_STEPS:-2}" \
  algo.early_stop_porcentage="${EARLY_STOP_PERCENTAGE:-0.8}" \
  algo.enable_dynamic_sampling=true \
  algo.use_token_level_loss_avg=true \
  checkpoint_path="$CHECKPOINT_PATH" \
  algo.policy.scheduler_factory.eta_min="${ETA_MIN:-9e-7}" \
  seed="${SEED:-1}" \
  task.env_runner.reset_type=ori \
  "${@:2}" 2>&1 | tee "$LOG_FILE"
