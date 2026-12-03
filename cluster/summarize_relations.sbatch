#!/usr/bin/env bash
#ASC --vanilla
#SBATCH --job-name=gar-R01-summary
#SBATCH --partition=zen4_0768
#SBATCH --qos=dev_zen4_0768
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
srun --ntasks=1 --input=/dev/null "${GAR_PYTHON}" "${GAR_PROJECT_ROOT}/scripts/summarize_relations.py" \
    --plan "$1" --ledger "$2" --output "$3"
