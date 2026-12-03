#!/usr/bin/env bash
#ASC --vanilla
#SBATCH --job-name=gar-quality-only
#SBATCH --partition=zen4_0768
#SBATCH --qos=dev_zen4_0768
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
srun --ntasks=1 "${GAR_PYTHON}" "${GAR_PROJECT_ROOT}/scripts/run_quality_only.py" \
    --plan "${GAR_PROJECT_ROOT}/reports/QUALITAET_ONLY/plan-2026-10-26.json" \
    --output-dir "${GAR_RUNS_ROOT}/quality-only-${SLURM_JOB_ID}"
