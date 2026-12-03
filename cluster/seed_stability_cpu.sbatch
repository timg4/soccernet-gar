#!/usr/bin/env bash
#SBATCH --job-name=gar-G05-gate
#SBATCH --partition=zen4_0768
#SBATCH --qos=dev_zen4_0768
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
srun --cpu-bind=cores --ntasks=1 --input=/dev/null "$GAR_PYTHON" "$GAR_PROJECT_ROOT/scripts/seed_stability.py" "$1" "$2"
