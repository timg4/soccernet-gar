#!/usr/bin/env bash
#ASC --vanilla
#SBATCH --job-name=gar-D10-schema-continue
#SBATCH --partition=zen4_0768
#SBATCH --qos=dev_zen4_0768
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:09:43
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
export OPENBLAS_NUM_THREADS=1
export ARROW_NUM_THREADS=1
srun --cpu-bind=cores --ntasks=1 --input=/dev/null "$GAR_PYTHON" "$GAR_PROJECT_ROOT/scripts/d10_schema_execution.py" run "$1"
