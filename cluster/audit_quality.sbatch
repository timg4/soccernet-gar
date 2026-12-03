#!/usr/bin/env bash
#ASC --vanilla
#SBATCH --job-name=gar-quality
#SBATCH --partition=zen4_0768
#SBATCH --qos=dev_zen4_0768
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
output="${GAR_RUNS_ROOT}/quality-${SLURM_JOB_ID}"
plan="${GAR_PROJECT_ROOT}/reports/QUALITAET/plan-2026-10-26.json"
srun --ntasks=1 "${GAR_PYTHON}" "${GAR_PROJECT_ROOT}/scripts/audit_tracking_quality.py" \
    --manifest "${GAR_DATA_ROOT}/train/train.json" --plan "${plan}" \
    --workers "${SLURM_CPUS_PER_TASK}" --output-dir "${output}"
srun --ntasks=1 "${GAR_PYTHON}" "${GAR_PROJECT_ROOT}/scripts/analyze_tracking_quality.py" \
    --audit "${output}/quality-audit.json" --plan "${plan}" \
    --protocol "${GAR_RUNS_ROOT}/grouped-protocol-20261025/protocol.json" \
    --ledger "${GAR_PROJECT_ROOT}/reports/grouped-full-runs-2026-10-25.txt" \
    --output "${output}/quality-analysis.json"
