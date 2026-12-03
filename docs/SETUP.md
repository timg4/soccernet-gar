# Setup

## Data-free tests

The default tests run on Python 3.12 or 3.13, on Linux and Windows:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

`pytest.ini` explicitly selects tests that run without private artifacts. Other tests cover PyTorch/PyG models, the original trainer, or historical prediction replays. They are separate from this check. Passing the default suite does not replace a GPU replay or confirm a competition score.

`requirements-dev.txt` specifies dependency ranges for these tests. It is not a lockfile of the historical training environment.

## Training environment

The experiments use OpenSportsLib at this commit:

```text
b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68
```

Historical GPU runs used a dedicated Python 3.12 environment with PyTorch 2.12.1+cu130 and PyG 2.8.1. CUDA and PyG installations must match the hardware. Do not update an environment while an experiment is running in it.

Install the pinned upstream checkout in a separate environment:

```bash
git clone https://github.com/OpenSportsLab/opensportslib.git external/opensportslib
git -C external/opensportslib checkout b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68
python -m pip install -e external/opensportslib
python -m pip install -r requirements-dev.txt
```

Configure PyTorch/PyG using the setup instructions from that OpenSportsLib revision, then verify the installation on the intended GPU. The upstream setup helper can replace the Torch stack, so use a dedicated environment. Tracking integration and video decoding require separate checks.

## Dataset

SoccerNet-GAR requires approved access through [Hugging Face](https://huggingface.co/datasets/OpenSportsLab/SoccerNet-GAR). Keep credentials in the personal credential store. Do not put tokens in configuration files, scripts, or commits.

The tracking revision used in the experiments is:

```text
589eba2aaa71da6c3fda7c2e6396e9fd6610a369
```

Expected extracted layout:

```text
tracking/
├── train/
│   ├── train.json
│   └── ... tracking Parquets
└── valid/
    ├── valid.json
    └── ... tracking Parquets
```

`scripts/download_tracking.py` can create a download plan, stage archives, and extract them. The initial plan resolves the `tracking` branch and records its revision in `download-lock.json`. Reproducing the experiments requires that revision to match the one above. A newer branch head is a different dataset version. This downloader is restricted to TRAIN and VALID.

```bash
python scripts/download_tracking.py --output-root data --plan
# Check the download lock and access approval before staging any media.
```

Do not download the data again if an approved local copy already exists. Data and generated run artifacts are excluded from Git.

## Configuration and Slurm

`configs/upstream_tracking.yaml` preserves the original reference configuration. It includes a historical upstream data path and loss-based checkpoint selection. Generate a separate configuration for a new run rather than overwriting the reference.

For example, prepare an E01 run without allocating a GPU or starting training:

```bash
python scripts/prepare_tracking_run.py \
  --data-root /path/to/tracking \
  --run-dir runs/e01-s42 \
  --seed 42 \
  --phase baseline \
  --selection-monitor balanced_accuracy
```

Preparation checks manifests, classes, and game separation. Tracking contents, timestamps, and a working GPU step still require their own checks. E01 selects checkpoints by BA/max; the learning-rate scheduler continues to monitor validation loss.

Slurm examples target MUSICA. Copy `cluster/musica.env.example.sh` to `cluster/musica.local.sh` and set the account, environment, data paths, and run directory. The local file stays untracked. Adapt partition names and resource requests for other systems.

Historical launch and freeze scripts are not general setup commands. Some expect previously bound artifacts and can submit dependent jobs. Read the experiment protocol and existing claims before starting them. The simple `baseline` path in `cluster/submit.sh` defaults to the original loss-based selection; it does not automatically implement the final G04 recipe.

## Reproducing the final pair

The submitted pair used seed 42, SUM epoch 65, and MEAN epoch 37. These epochs are outcomes of the original selection procedure, not a prescribed training duration. Weights, frozen source archives, and individual run manifests are not distributed here. A checkout alone therefore cannot reproduce the exact predictions.

Before evaluation, align full class vectors by semantic name, explicitly restore the correct SUM/MEAN operators, and verify each component against its own historical predictions. Fixed fusion averages in Float64 before selecting the class. Individual components retain their native class priority for exact ties; the final pair uses alphabetical tie priority.

Test labels are not needed for setup or technical replays. Define new architecture comparisons on game-disjoint TRAIN folds. The previously used official VALID split is not a fresh independent holdout.
