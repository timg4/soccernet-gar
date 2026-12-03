#!/usr/bin/env bash
#SBATCH --job-name=gar-trajectory-check
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=dev_zen4_0768_h100x4
#SBATCH --gres=gpu:1
#SBATCH --threads-per-core=1
#SBATCH --time=00:10:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
source_run="${1:?Source reference run required}"
structure_report="${2:?Completed full input audit required}"
output="${GAR_RUNS_ROOT}/trajectory-check-${SLURM_JOB_ID}"
srun --ntasks=1 "${GAR_PYTHON}" "${GAR_PROJECT_ROOT}/scripts/check_trajectory_prototype.py" \
    --source-run "${source_run}" --structure-report "${structure_report}" \
    --osl-root "${GAR_OSL_ROOT}" --output-dir "${output}"
