#!/usr/bin/env bash
# Evaluation (rollout-only, no training) for QueST on MetaWorld ML45_PRISE (5 test tasks).
#
# Counterpart to scripts/quest/stage_3_ript/metaworld_ML45_prise.sh (RL training).
# Runs eval_quest.py, which splits the 5 test tasks across the torchrun ranks,
# rolls out the policy in the live MetaWorld envs and reports per-task / overall
# success rates.
#
# Prereqs:
#   1. Place the 5 test-task hdf5 demos at:
#        ${data_prefix}/metaworld/ML45_PRISE/test/<env_name>.hdf5
#      (box-close-v2, disassemble-v2, hand-insert-v2, pick-place-wall-v2, stick-pull-v2)
#      (only used to drive task-id sampling; rollouts come from the live env)
#   2. Set checkpoint_path below to your SFT or RIPT QueST checkpoint (.pth).
#   3. Keep the QueST architecture (block_32_ds_4) aligned with the checkpoint.
#   MUJOCO_GL=egl is required for MetaWorld offscreen rendering.
#
# Init-coverage controls (each env has a fixed pool of 50 init/goal Tasks):
#   EVAL_PER_INIT (bool, default false)
#     false -> randomly sample `rollouts_per_env` inits WITH REPLACEMENT (default).
#     true  -> enumerate every init in the pool and run each EVAL_ROLLOUTS_PER_INIT
#              times (deterministic full coverage). Total rollouts/env = 50 * x.
#   EVAL_ROLLOUTS_PER_INIT (int x, default 1): repeats per init when EVAL_PER_INIT=true.
#   To enlarge N (distinct inits) across runs, change `seed` -- it regenerates the
#   50-per-env pool (benchmark_seed is tied to seed).
#
# Task split selection (EVAL_MODE):
#   test (default) -> 5 test tasks | train -> 45 train tasks | all -> 50 tasks
#
# Usage:
#   bash scripts/quest/eval/metaworld_ML45_prise.sh <NUM_PROCESSES> [extra hydra overrides...]
#   bash scripts/quest/eval/metaworld_ML45_prise.sh 2 checkpoint_path=/path/to/model.pth
#   # evaluate all 45 train + 5 test = 50 tasks:
#   EVAL_MODE=all bash scripts/quest/eval/metaworld_ML45_prise.sh 2
#   # full deterministic coverage, each of the 50 inits run 3 times:
#   EVAL_PER_INIT=true EVAL_ROLLOUTS_PER_INIT=3 bash scripts/quest/eval/metaworld_ML45_prise.sh 5

set -euo pipefail

NUM_PROCESSES="${1:-2}"
# Which task split to evaluate:
#   test -> 5 ML45_PRISE test tasks (default)
#   train -> 45 train tasks
#   all  -> 45 train + 5 test = 50 tasks
EVAL_MODE="${EVAL_MODE:-test}"
EVAL_PER_INIT="${EVAL_PER_INIT:-false}"
EVAL_ROLLOUTS_PER_INIT="${EVAL_ROLLOUTS_PER_INIT:-1}"
PYTHON_BIN="${PYTHON:-python}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN=python3
fi

mkdir -p outputlogs
RUN_TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="outputlogs/eval_metaworld_ML45_prise_${RUN_TS}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

MASTER_PORT=$("$PYTHON_BIN" -c "import socket; s=socket.socket(); s.bind(('', 0)); print(s.getsockname()[1]); s.close()")
echo "[launcher] logging to ${LOG_FILE}"
echo "[launcher] torchrun nproc_per_node=${NUM_PROCESSES} master_port=${MASTER_PORT} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "[launcher] eval_quest.py splits the 5 ML45_PRISE test tasks across ranks (gloo backend, rank -> device by rank % visible_cuda_count)"

MUJOCO_GL=egl torchrun --nproc_per_node="${NUM_PROCESSES}" --master_port="${MASTER_PORT}" eval_quest.py --config-name=train_prior_rl.yaml \
  task=metaworld_ml45_prise_rl \
  task.mode="${EVAL_MODE}" \
  algo=quest_rl \
  exp_name=retain_eval_ML45 \
  variant_name=eval_merged_pretrained_e0090_50tasks_seed10000 \
  rollout.rollouts_per_env=50 \
  rollout.num_parallel_envs=1 \
  task.env_runner.eval_per_init="${EVAL_PER_INIT}" \
  task.env_runner.eval_rollouts_per_init="${EVAL_ROLLOUTS_PER_INIT}" \
  checkpoint_path="${METAWORLD_CHECKPOINT:-models/metaworld_merged.pth}" \
  task.env_runner.reset_type=ori \
  seed=10000 \
  "${@:2}"

# unseen :   
#   - handle-press-side-v2
#   - plate-slide-side-v2
#   - push-v2
#   - window-close-v2
#   - button-press-wall-v2

# test :
#   - 'box-close-v2',
#   - 'disassemble-v2',
#   - 'hand-insert-v2',
#   - 'pick-place-wall-v2',
#   - 'stick-pull-v2
