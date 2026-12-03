#!/usr/bin/env bash
#ASC --vanilla
#SBATCH --job-name=gar-R01-summary-fixed
#SBATCH --partition=zen4_0768
#SBATCH --qos=dev_zen4_0768
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/cluster/slurm_cpu_binding.sh"
source "${SLURM_SUBMIT_DIR}/cluster/summarize_relations.sbatch" "$@"
