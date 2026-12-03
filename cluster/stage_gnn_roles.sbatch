#!/usr/bin/env bash
#ASC --vanilla
#SBATCH --job-name=gar-role-source
#SBATCH --partition=zen4_0768
#SBATCH --qos=dev_zen4_0768
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:10:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
export HF_HUB_DISABLE_PROGRESS_BARS=1
srun --cpu-bind=cores --ntasks=1 --input=/dev/null "${GAR_PYTHON}" "${GAR_PROJECT_ROOT}/scripts/stage_role_training_data.py" "$@"
