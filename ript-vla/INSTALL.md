# RIPT-VLA installation

The MetaWorld and LIBERO QueST pipelines use the same `quest_5090` conda
environment. Do not mix packages from `~/.local`; all provided launchers set
`PYTHONNOUSERSITE=1`.

## 1. Create the environment

```bash
conda create -n quest_5090 python=3.10.14 -y
conda activate quest_5090
export PYTHONNOUSERSITE=1

python -m pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 \
  --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e .
```

The CUDA 13.0 wheels are required for RTX 5090 (`sm_120`). Verify the active
interpreter before running an experiment:

```bash
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.__file__)'
```

## 2. Install benchmark sources

MetaWorld can be installed as a regular package:

```bash
python -m pip install "git+https://github.com/Farama-Foundation/Metaworld.git@master#egg=metaworld"
```

Keep LIBERO outside this repository and expose its repository root through
`PYTHONPATH`:

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git /path/to/LIBERO
python -m pip install -e /path/to/LIBERO
export LIBERO_SOURCE_ROOT=/path/to/LIBERO
export PYTHONPATH="$LIBERO_SOURCE_ROOT:${PYTHONPATH:-}"
```

## 3. Configure LIBERO assets and data

Initialize LIBERO once so that `~/.libero/config.yaml` points to its assets,
BDDL files, and initial states. Download the official demonstrations separately.
RIPT expects the following layout:

```text
$RIPT_DATA_DIR/
└── libero/
    └── libero_10/
        ├── KITCHEN_SCENE3_..._demo.hdf5
        └── ...
```

Set experiment paths without editing tracked configuration files:

```bash
export RIPT_DATA_DIR=/path/to/datasets
export RIPT_OUTPUT_DIR=/path/to/experiments
```

The local release dataset is stored at
`/path/to/release/datasets/libero/libero_10`, so its corresponding
`RIPT_DATA_DIR` is `/path/to/release/datasets`.

## 4. Validate the installation

```bash
PYTHONNOUSERSITE=1 PYTHONPATH="$LIBERO_SOURCE_ROOT" \
conda run -n quest_5090 python -c \
  'import torch, metaworld, libero; print(torch.__version__, torch.version.cuda)'
```

See [README.md](README.md) for SFT, merge, MetaWorld RIPT, LIBERO RIPT, and
evaluation commands.

The release requirements deliberately pin `robosuite==1.4.1`. Newer robosuite
releases removed modules used by the compatible LIBERO checkout. `cycler` and
`python-dateutil` are also explicit because user-site isolation otherwise hides
missing transitive Matplotlib dependencies.
