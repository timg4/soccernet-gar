#!/usr/bin/env bash
#SBATCH --job-name=gar-E12
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --gres=gpu:1
#SBATCH --threads-per-core=1
#SBATCH --time=03:00:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
for run_dir in "$@"; do
    srun --ntasks=1 "${GAR_PYTHON}" "${GAR_PROJECT_ROOT}/scripts/train_trajectory.py" \
        --run-dir "${run_dir}" --osl-root "${GAR_OSL_ROOT}"
done
