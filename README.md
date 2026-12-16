# Paper reproduction code

This directory contains two clean release worktrees:

- `RLinf`: pi05 reinforcement learning and evaluation.
- `ript-vla`: QueST SFT, checkpoint merging, and RIPT reinforcement learning.

Benchmark source trees and generated experiment logs are not vendored. Model
checkpoints required by the QueST experiments are included under
`ript-vla/models/`.

## RLinf + pi05

Install the official embodied OpenPI environment:

```bash
cd RLinf
bash requirements/install.sh embodied --model openpi --env metaworld \
  --venv .venv-openpi-metaworld
source .venv-openpi-metaworld/bin/activate
```

Run MetaWorld PPO or evaluation:

```bash
MODEL_PATH=/path/to/pi05-checkpoint scripts/run_metaworld_pi05_rl.sh

MODEL_PATH=/path/to/pi05-checkpoint TASK_SUITE_NAME=metaworld_50 \
  scripts/run_metaworld_pi05_eval_aligned.sh
```

The checkpoint must contain `model.safetensors` and
`assets/metaworld_pi05_tasklist_50eps_224/norm_stats.json`. Both launchers run
detached by default and write logs/PID files below the sibling `outputlogs/`
directory. Set `DETACH=0` for foreground execution. On multi-GPU evaluation,
`EVAL_NUM_ENVS` must be divisible by the number of environment workers.

For LIBERO, install the official RLinf environment with:

```bash
bash requirements/install.sh embodied --model openpi --env maniskill_libero \
  --venv .venv-openpi-libero
```

Then run `scripts/run_libero_pi05_rl.sh` with `MODEL_PATH` and
`LIBERO_SOURCE_ROOT` set. The launcher directly uses
`examples/embodiment/config/libero_10_ppo_openpi_pi05.yaml`.

## RIPT-VLA + QueST

Use one conda environment for both benchmarks:

```bash
cd ript-vla
conda activate quest_5090
export PYTHONNOUSERSITE=1
export RIPT_DATA_DIR=/path/to/release/datasets
export RIPT_OUTPUT_DIR=/path/to/experiments
```

Run MetaWorld or LIBERO-LONG RIPT:

```bash
bash scripts/quest/stage_3_ript/metaworld_ML45_prise.sh 1

export LIBERO_SOURCE_ROOT=/path/to/LIBERO
bash scripts/quest/stage_3_ript/libero_long.sh 1
```

See [`ript-vla/INSTALL.md`](ript-vla/INSTALL.md) for the complete environment and
dataset setup, and [`ript-vla/README.md`](ript-vla/README.md) for SFT, merging,
RL, and evaluation workflows.

