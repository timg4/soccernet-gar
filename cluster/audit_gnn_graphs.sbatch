#!/usr/bin/env bash
#ASC --vanilla
#SBATCH --job-name=gar-GNN-audit
#SBATCH --partition=zen4_0768
#SBATCH --qos=dev_zen4_0768
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:10:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
srun --cpu-bind=cores --ntasks=1 --input=/dev/null "${GAR_PYTHON}" "${GAR_PROJECT_ROOT}/scripts/audit_gnn_graphs.py" "$@" --workers 4
