#!/usr/bin/env bash
#SBATCH --job-name=gar-replay-valid
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=dev_zen4_0768_h100x4
#SBATCH --gres=gpu:1
#SBATCH --threads-per-core=1
#SBATCH --time=00:10:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
for run_dir in "$@"; do
    srun --ntasks=1 "${GAR_PYTHON}" "${GAR_PROJECT_ROOT}/scripts/replay_tracking_validation.py" \
        --run-dir "${run_dir}" --osl-root "${GAR_OSL_ROOT}"
done
