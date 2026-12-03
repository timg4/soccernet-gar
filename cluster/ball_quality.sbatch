#!/usr/bin/env bash
#SBATCH --job-name=gar-Q03
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --gres=gpu:1
#SBATCH --threads-per-core=1
#SBATCH --time=02:00:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
ledger="$1"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    run="$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${ledger}")"
    [[ -n "${run}" ]]
    srun --ntasks=1 --input=/dev/null "${GAR_PYTHON}" "${GAR_PROJECT_ROOT}/scripts/run_ball_quality.py" \
        --run-dir "${run}" --osl-root "${GAR_OSL_ROOT}"
else
    while IFS= read -r run; do
        [[ -n "${run}" ]]
        srun --ntasks=1 --input=/dev/null "${GAR_PYTHON}" "${GAR_PROJECT_ROOT}/scripts/run_ball_quality.py" \
            --run-dir "${run}" --osl-root "${GAR_OSL_ROOT}"
    done < "${ledger}"
fi
