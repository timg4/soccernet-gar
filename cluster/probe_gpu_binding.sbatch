#!/usr/bin/env bash
#SBATCH --job-name=gar-R01-binding-probe
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --gres=gpu:1
#SBATCH --threads-per-core=1
#SBATCH --time=00:01:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
source "${SLURM_SUBMIT_DIR}/cluster/slurm_cpu_binding.sh"
srun --ntasks=1 --input=/dev/null "${GAR_PYTHON}" "${GAR_PROJECT_ROOT}/scripts/check_gpu_binding.py" --output "$1"
