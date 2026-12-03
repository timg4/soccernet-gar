#!/usr/bin/env bash
# Copy to cluster/musica.local.sh on MUSICA, then fill in your account
# and your dedicated GAR environment. See MUSICA_START.md.
# This file is sourced on the login node and again inside every batch job.

export GAR_ACCOUNT=""

: "${DATA:?MUSICA DATA is unset; supply your actual project-storage paths}"
export GAR_CONDA_PREFIX="${DATA}/envs/sngar"
source "${HOME}/miniforge3/bin/activate" "${GAR_CONDA_PREFIX}"
export GAR_PYTHON="${GAR_CONDA_PREFIX}/bin/python"
export GAR_OSL_ROOT="${DATA}/software/opensportslib-gar"
export GAR_DATA_ROOT="${DATA}/sngar-data/tracking"
export GAR_RUNS_ROOT="${DATA}/sngar-runs"

# Keep tokens in the normal private HF credential store, not in this file.
# Set only the download cache here, not HF_HOME (which also contains tokens).
export HF_HUB_CACHE="${DATA}/sngar-cache/hub"
export HF_DATASETS_CACHE="${DATA}/sngar-cache/datasets"
