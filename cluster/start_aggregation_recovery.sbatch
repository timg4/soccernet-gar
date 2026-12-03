#!/usr/bin/env bash
#ASC --vanilla
#SBATCH --job-name=gar-G03-recovery-preflight
#SBATCH --partition=zen4_0768
#SBATCH --qos=dev_zen4_0768
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
cd "$GAR_PROJECT_ROOT"
srun --cpu-bind=cores --ntasks=1 --input=/dev/null "$GAR_PYTHON" -m unittest discover -s tests -p test_validation_capture.py -v
srun --cpu-bind=cores --ntasks=1 --input=/dev/null "$GAR_PYTHON" -m unittest discover -s tests -p test_dispatch_capture.py -v
srun --cpu-bind=cores --ntasks=1 --input=/dev/null "$GAR_PYTHON" "$GAR_PROJECT_ROOT/scripts/start_aggregation_recovery.py" --specification "$1"
