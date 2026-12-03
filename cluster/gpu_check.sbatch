#!/usr/bin/env bash
#SBATCH --job-name=gar-gpu-check
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --gres=gpu:1
#SBATCH --threads-per-core=1
#SBATCH --time=00:10:00

# MUSICA comfort mode: one GPU, no full-node allocation.
set -euo pipefail
: "${SLURM_SUBMIT_DIR:?Submit using bash cluster/submit.sh check}"
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
run_dir="${GAR_RUNS_ROOT}/gpu-check-${SLURM_JOB_ID}"
mkdir -p -- "${run_dir}"
srun --ntasks=1 "${GAR_PYTHON}" "${GAR_PROJECT_ROOT}/scripts/gpu_check.py" \
    --output "${run_dir}/gpu-check.json"
