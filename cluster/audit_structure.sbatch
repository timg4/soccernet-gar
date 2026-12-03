#!/usr/bin/env bash
#ASC --vanilla
#SBATCH --job-name=gar-structure
#SBATCH --partition=zen4_0768
#SBATCH --qos=dev_zen4_0768
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
output="${GAR_RUNS_ROOT}/structure-${SLURM_JOB_ID}/tracking-structure.json"
srun --ntasks=1 "${GAR_PYTHON}" "${GAR_PROJECT_ROOT}/scripts/audit_tracking_structure.py" \
    --data-root "${GAR_DATA_ROOT}" --workers "${SLURM_CPUS_PER_TASK}" --output "${output}"
