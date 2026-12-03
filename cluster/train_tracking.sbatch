#!/usr/bin/env bash
#SBATCH --job-name=gar-baseline
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --gres=gpu:1
#SBATCH --threads-per-core=1
#SBATCH --time=03:00:00

set -euo pipefail
: "${SLURM_SUBMIT_DIR:?Submit using bash cluster/submit.sh smoke or baseline}"
source "${SLURM_SUBMIT_DIR}/cluster/common.sh"
: "${GAR_OSL_ROOT:?Set GAR_OSL_ROOT}"
run_dir="${1:?Missing prepared run directory}"
extra_args=()
if [[ -n "${2:-}" ]]; then
    extra_args=(--require-smoke-run "$2")
fi
[[ -f "${run_dir}/config.yaml" ]]
[[ -f "${run_dir}/manifest-audit.json" ]]

# The launcher checks CUDA and the installed OSL location again inside Slurm.
# Preserve Slurm's CUDA_VISIBLE_DEVICES; do not overwrite it with physical IDs.
srun --ntasks=1 "${GAR_PYTHON}" "${GAR_PROJECT_ROOT}/scripts/train_tracking.py" \
    --run-dir "${run_dir}" --osl-root "${GAR_OSL_ROOT}" "${extra_args[@]}"
