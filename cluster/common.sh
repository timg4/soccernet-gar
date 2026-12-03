#!/usr/bin/env bash
# Sourced by submit.sh and the Slurm scripts. Does not submit any jobs.
set -euo pipefail

GAR_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export GAR_PROJECT_ROOT
GAR_LOCAL_CONFIG="${GAR_PROJECT_ROOT}/cluster/musica.local.sh"
if [[ ! -f "${GAR_LOCAL_CONFIG}" ]]; then
    printf '%s\n' 'Create cluster/musica.local.sh from cluster/musica.env.example.sh first.' >&2
    exit 2
fi
# Activation hooks can reference unset shell variables.
set +u
source "${GAR_LOCAL_CONFIG}"
set -euo pipefail

: "${GAR_PYTHON:?Set GAR_PYTHON in musica.local.sh}"
: "${GAR_RUNS_ROOT:?Set GAR_RUNS_ROOT in musica.local.sh}"
if [[ "${GAR_RUNS_ROOT}" != /* ]]; then
    printf '%s\n' 'GAR_RUNS_ROOT must be an absolute Linux path.' >&2
    exit 2
fi
command -v "${GAR_PYTHON}" >/dev/null
export PYTHONUNBUFFERED=1
# Avoid many BLAS threads per DataLoader worker; tune after profiling.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
umask 077
