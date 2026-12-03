#!/usr/bin/env bash
#SBATCH --job-name=gar-R01-bindfix
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --gres=gpu:1
#SBATCH --threads-per-core=1
#SBATCH --time=02:59:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR}/cluster/slurm_cpu_binding.sh"
source "${SLURM_SUBMIT_DIR}/cluster/relations.sbatch" "$@"
