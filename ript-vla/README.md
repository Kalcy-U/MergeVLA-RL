# RIPT-VLA Reproduction

This repository contains the QueST implementation used for supervised fine-tuning,
checkpoint merging, and RIPT reinforcement learning on MetaWorld and LIBERO.

## Installation

Create the QueST environment and install this repository:

```bash
conda create -n quest_5090 python=3.10.14 -y
conda activate quest_5090
pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 \
  --index-url https://download.pytorch.org/whl/cu130
pip install -e .
```

Install the benchmarks separately; their source trees are intentionally not
vendored in this release:

```bash
pip install "git+https://github.com/Farama-Foundation/Metaworld.git@master#egg=metaworld"
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git ../LIBERO
pip install -e ../LIBERO
```

Download the datasets using the official benchmark instructions. Set portable
paths with environment variables:

```bash
export RIPT_DATA_DIR=/path/to/datasets
export RIPT_OUTPUT_DIR=/path/to/experiments
```

For MetaWorld ML45_PRISE, the expected demonstration layout is
`$RIPT_DATA_DIR/metaworld/ML45_PRISE/{train,test}/*.hdf5`. For LIBERO, follow
the official [dataset guide](https://lifelong-robot-learning.github.io/LIBERO/html/algo_data/datasets.html).

If the conda environment is shadowed by packages in `~/.local`, use
`PYTHONNOUSERSITE=1`. The provided RL launchers set this automatically.

## Checkpoints

The release includes:

- `models/metaworld_sft.pth`: MetaWorld few-shot SFT initialization.
- `models/metaworld_merged.pth`: merged MetaWorld checkpoint.
- `models/LIBERO_LONG_sft.pth`: LIBERO-10/LIBERO-LONG SFT initialization.

## Supervised fine-tuning

QueST uses an optional autoencoder pre-training stage followed by SFT. The
LIBERO-LONG commands are:

```bash
bash scripts/quest/stage_1_autoencoder/libero_long.sh
bash scripts/quest/stage_2_sft/libero_long.sh
```

Set `checkpoint_path` in the Stage-2 command to the Stage-1 checkpoint. Other
LIBERO suites use the corresponding scripts in the same directories.

## Checkpoint merging

Merge two compatible QueST checkpoints with equal weights:

```bash
python merge.py \
  --ckpt1 /path/to/first.pth \
  --ckpt2 /path/to/second.pth \
  --output models/merged.pth
```

## RIPT reinforcement learning

Run MetaWorld ML45_PRISE RIPT from the included SFT checkpoint:

```bash
conda activate quest_5090
export RIPT_DATA_DIR=/path/to/datasets
export RIPT_OUTPUT_DIR=/path/to/experiments
bash scripts/quest/stage_3_ript/metaworld_ML45_prise.sh 2
```

Override any Hydra option after the GPU count. For example, a single-task smoke
run is:

```bash
WANDB_MODE=disabled bash scripts/quest/stage_3_ript/metaworld_ML45_prise.sh 1 \
  'task.task_names_to_use=[box-close-v2]' \
  task.rollouts_per_env=1 rollout.rollouts_per_env=1 \
  task.env_runner.num_parallel_envs=1 rollout.num_parallel_envs=1 \
  train_dataloader.batch_size=1 training.n_steps=1
```

Run LIBERO-LONG RIPT after installing LIBERO and downloading its dataset:

```bash
bash scripts/quest/stage_3_ript/libero_long.sh 1
```

Use `METAWORLD_SFT_CHECKPOINT` or `LIBERO_CHECKPOINT` to replace the bundled
initialization checkpoint. Logs are written to `outputlogs/`; checkpoints and
experiment metadata are written below `$RIPT_OUTPUT_DIR`.

## Evaluation

Evaluate the bundled merged MetaWorld checkpoint on the five held-out tasks:

```bash
bash scripts/quest/eval/metaworld_ML45_prise.sh 1
```

Set `EVAL_MODE=all` for all 50 tasks or `METAWORLD_CHECKPOINT=/path/model.pth`
to evaluate another checkpoint.

## Citation

See the project paper: [Interactive Post-Training for Vision-Language-Action Models](https://arxiv.org/abs/2505.17016).
