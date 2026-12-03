#!/usr/bin/env bash
#SBATCH --job-name=gar-setup
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --gres=gpu:1
#SBATCH --threads-per-core=1
#SBATCH --time=01:00:00

# Backend installation needs visible hardware so OSL does not choose CPU wheels.
set -euo pipefail
: "${SLURM_SUBMIT_DIR:?Submit using bash cluster/submit.sh setup}"
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
: "${GAR_CONDA_PREFIX:?Set the dedicated GAR environment prefix}"
: "${GAR_OSL_ROOT:?Set GAR_OSL_ROOT}"
"${GAR_PYTHON}" - "${GAR_CONDA_PREFIX}" "${GAR_OSL_ROOT}" <<'PY'
from pathlib import Path
import subprocess, sys
import opensportslib
prefix, root = map(lambda x: Path(x).resolve(), sys.argv[1:])
if prefix.name != 'sngar' or Path(sys.prefix).resolve() != prefix:
    raise RuntimeError('Setup must run in the dedicated sngar environment')
if not Path(opensportslib.__file__).resolve().is_relative_to(root):
    raise RuntimeError('OpenSportsLib must be installed from GAR_OSL_ROOT')
revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
if revision != 'b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68':
    raise RuntimeError('Unexpected OpenSportsLib revision')
PY
srun --ntasks=1 "${GAR_CONDA_PREFIX}/bin/opensportslib" setup --pyg
mkdir -p -- "${GAR_RUNS_ROOT}/setup-${SLURM_JOB_ID}"
"${GAR_PYTHON}" "${GAR_PROJECT_ROOT}/scripts/check_environment.py" \
    --output "${GAR_RUNS_ROOT}/setup-${SLURM_JOB_ID}/environment-check.json"
"${GAR_PYTHON}" -m pip freeze > "${GAR_RUNS_ROOT}/setup-${SLURM_JOB_ID}/requirements-lock.txt"
