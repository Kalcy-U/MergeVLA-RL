#!/usr/bin/env bash
# RIPT-VLA (RLOO) post-training for QueST on MetaWorld ML45_PRISE (5 test tasks).
#
# Prereqs:
#   1. Place the 5 test-task hdf5 demos at:
#        ${data_prefix}/metaworld/ML45_PRISE/test/<env_name>.hdf5
#      (box-close-v2, disassemble-v2, hand-insert-v2, pick-place-wall-v2, stick-pull-v2)
#   2. Set checkpoint_path below to your few-shot SFT QueST checkpoint (.pth).
#   3. The default QueST architecture is block_32_ds_4; keep it aligned with the SFT ckpt.
#
# Usage:
#   bash scripts/quest/stage_3_ript/metaworld_ML45_prise.sh <NUM_PROCESSES>
#   bash scripts/quest/stage_3_ript/metaworld_ML45_prise.sh 2 algo.num_ppo_epochs=0 variant_name=...
# MUJOCO_GL=egl is required for MetaWorld offscreen rendering.

set -euo pipefail
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

NUM_PROCESSES="${1:-2}"
PYTHON_BIN="${PYTHON:-python}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN=python3
fi

mkdir -p outputlogs
RUN_TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="outputlogs/metaworld_ML45_prise_${RUN_TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

MASTER_PORT=$("$PYTHON_BIN" -c "import socket; s=socket.socket(); s.bind(('', 0)); print(s.getsockname()[1]); s.close()")
echo "[launcher] logging to ${LOG_FILE}"
echo "[launcher] torchrun nproc_per_node=${NUM_PROCESSES} master_port=${MASTER_PORT} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "[launcher] train_ript.py maps rank -> CUDA device by rank % visible_cuda_count and uses gloo/manual grad sync"

MUJOCO_GL=egl torchrun --nproc_per_node="${NUM_PROCESSES}" --master_port="${MASTER_PORT}" train_ript.py --config-name=train_prior_rl.yaml \
  task=metaworld_ml45_prise_rl \
  algo=quest_rl \
  exp_name=quest_rl_ML45 \
  variant_name=early_e010_batch_size60_ppo_epoch_5_rloo_8_stop_0.8_dynamic \
  train_dataloader.batch_size=60 \
  algo.rloo_batch_size=8 \
  algo.ppo_batch_size=8 \
  algo.num_ppo_epochs=25 \
  rollout.rollouts_per_env=50 \
  rollout.num_parallel_envs=1 \
  training.n_steps=120 \
  training.rollout_steps=2 \
  algo.early_stop_porcentage=0.8 \
  algo.enable_dynamic_sampling=true \
  algo.use_token_level_loss_avg=true \
  training.save_interval=10 \
  checkpoint_path="${METAWORLD_SFT_CHECKPOINT:-models/metaworld_sft.pth}" \
  algo.policy.scheduler_factory.eta_min=9e-7 \
  task.env_runner.reset_type=ori \
  "${@:2}"
