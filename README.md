# SoccerNet GAR with tracking and GIN

Research code for group activity recognition on SoccerNet: classify a short sequence of ball and player positions into one of ten football actions.

The current approach combines two GIN models. One sums neighbor messages; the other averages them. Their full class probability vectors are averaged with fixed 50/50 weights. This submission scored **78.9445% balanced accuracy** on Codabench, compared with the documented challenge baseline of 78.6355%. The score is from submission 1033011 on November 4, 2026, not a live leaderboard result.

![Nine controlled experiments on game-disjoint folds; the fixed SUM/MEAN ensemble and BA-based checkpoint selection were adopted](docs/img/experiments.png)

Every change was tested against a control on the same game-disjoint folds; negative results are kept in [docs/RESULTS.md](docs/RESULTS.md).

## Model

```text
16 timepoints × 23 object slots × 8 features
    → input projection 8 → 64
    → 20 GIN layers per timepoint
    → mean pooling over nodes
    → learned temporal position encoding and temporal max pooling
    → classification head 64 → 64 → 10
    → softmax
```

The eight features are x/y position, three ball/team indicators, x/y displacement, and ball height. Displacements are differences between sampled timepoints, not velocities in m/s. Missing objects retain the original implementation's sentinel values.

The graph connects the ball to every observed player and connects players within each team using available tactical roles. SUM and MEAN differ only in neighbor aggregation inside the GIN layers. Both use the same spatial mean pooling and temporal max pooling. Each model has 180,510 parameters.

See [Architecture](docs/ARCHITECTURE.md) for feature construction, scaling, missing values, and tensor shapes.

## Results

| Model on the same game-disjoint development folds | Balanced accuracy |
| --- | ---: |
| Original GIN with SUM and BA-based checkpoint selection | 77.1285% |
| Original GIN with MEAN | 77.4491% |
| Fixed 50/50 ensemble | **78.4834%** |

The ensemble improves internal BA by 1.3550 percentage points, with positive differences in all three folds. The pooled gain remains positive but smaller with two additional seeds. TACKLE recall falls in all three seeds, so the overall gain does not extend to every class.

These development scores and the Codabench score come from different evaluations. The development games have been used repeatedly during research and are not a fresh holdout. The [experiment results](docs/RESULTS.md) also cover unsuccessful extensions.

## Getting started

The data-free checks need Python 3.12 or 3.13 and the development dependencies:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# PowerShell:  .venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest
```

The default tests cover class alignment, fixed fusion, metrics, data preparation, and geometry diagnostics using synthetic examples. They need no SoccerNet data, GPU, or cluster access. GPU integration and original-trainer regression checks are separate.

Training requires approved SoccerNet-GAR access, PyTorch/PyG, and the pinned OpenSportsLib version. See [Setup](docs/SETUP.md).

## Repository layout

| Directory | Contents |
| --- | --- |
| `gar_models/` | Model adapters, aggregation, fixed fusion, and diagnostics |
| `scripts/` | Data preparation, experiments, prediction replays, and evaluation |
| `tests/` | Data-free checks and additional model/trainer regression tests |
| `configs/` | Preserved upstream reference configuration |
| `cluster/` | Slurm scripts and an example local environment configuration |
| `research/` | Source notes and templates for inspecting tracking clips |
| `docs/` | Architecture, setup, and experiment results |

This is a research repository, not a package with a single training command. Some historical scripts require local manifests, frozen source archives, or weights. Dataset files, videos, weights, individual tracking examples, and internal execution records are not included. The default test suite covers the parts that run without those artifacts.

## Baseline and references

The original architecture and trainer come from [OpenSportsLib](https://github.com/OpenSportsLab/opensportslib/tree/b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68), following [Pixels or Positions: Benchmarking Modalities in Group Activity Recognition](https://arxiv.org/abs/2511.12606). Challenge: [SoccerNet GAR2027](https://github.com/SoccerNet/sn-gar-2027). Competition: [Codabench](https://www.codabench.org/competitions/18326/).

This repository contains our experiments on that baseline. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and external components.
