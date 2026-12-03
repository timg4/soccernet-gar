#!/usr/bin/env bash
#SBATCH --job-name=gar-G03-one-fold-recovery
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --gres=gpu:1
#SBATCH --threads-per-core=1
#SBATCH --time=02:55:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
srun --cpu-bind=cores --ntasks=1 --input=/dev/null "$GAR_PYTHON" "$GAR_PROJECT_ROOT/scripts/run_aggregation_recovery.py" --run-dir "$1" --osl-root "$GAR_OSL_ROOT"
