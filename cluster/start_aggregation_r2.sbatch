#!/usr/bin/env bash
#ASC --vanilla
#SBATCH --job-name=gar-G03-preflight
#SBATCH --partition=zen4_0768
#SBATCH --qos=dev_zen4_0768
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
cd "$GAR_PROJECT_ROOT"
srun --cpu-bind=cores --ntasks=1 --input=/dev/null "$GAR_PYTHON" -m unittest discover -s tests -p test_aggregation.py -v
srun --cpu-bind=cores --ntasks=1 --input=/dev/null "$GAR_PYTHON" "$GAR_PROJECT_ROOT/scripts/start_aggregation.py" --specification "$1" --osl-root "$GAR_OSL_ROOT"
