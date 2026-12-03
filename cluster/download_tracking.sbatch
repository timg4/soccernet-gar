#!/usr/bin/env bash
#ASC --vanilla
#SBATCH --job-name=gar-download
#SBATCH --partition=zen4_0768
#SBATCH --qos=zen4_0768
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00

set -euo pipefail
: "${SLURM_SUBMIT_DIR:?Submit from the GAR project directory}"
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
: "${GAR_DATA_ROOT:?Set GAR_DATA_ROOT}"
srun --ntasks=1 "${GAR_PYTHON}" "${GAR_PROJECT_ROOT}/scripts/download_tracking.py" \
    --output-root "$(dirname -- "${GAR_DATA_ROOT}")" --download
