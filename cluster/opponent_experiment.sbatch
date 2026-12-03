#!/usr/bin/env bash
#SBATCH --job-name=gar-G07-opponents
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --gres=gpu:1
#SBATCH --threads-per-core=1
#SBATCH --time=02:55:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
srun --cpu-bind=cores --ntasks=1 --input=/dev/null "$GAR_PYTHON" "$GAR_PROJECT_ROOT/scripts/opponent_experiment.py" "$1" "$2"
