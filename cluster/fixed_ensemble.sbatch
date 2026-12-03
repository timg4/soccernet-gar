#!/usr/bin/env bash
#ASC --vanilla
#SBATCH --job-name=gar-E02-probabilities
#SBATCH --partition=zen4_0768
#SBATCH --qos=dev_zen4_0768
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:10:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
export OPENBLAS_NUM_THREADS=1
export ARROW_NUM_THREADS=1
srun --cpu-bind=cores --ntasks=1 --input=/dev/null "${GAR_PYTHON}" "${GAR_PROJECT_ROOT}/scripts/infer_fixed_ensemble.py" \
  --plan "$1" --plan-sha256 "$2" --fold "${SLURM_ARRAY_TASK_ID}" \
  --output "$3/fold-${SLURM_ARRAY_TASK_ID}" --osl-root "${GAR_OSL_ROOT}"
