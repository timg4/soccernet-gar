#!/usr/bin/env bash
# Usage: bash cluster/submit.sh setup|check|download|smoke|baseline [seed]
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

phase="${1:-}"
seed="${2:-42}"
case "${phase}" in
    setup|check|download|smoke|baseline) ;;
    *) printf '%s\n' 'Usage: bash cluster/submit.sh setup|check|download|smoke|baseline [seed]' >&2; exit 2 ;;
esac
if [[ ! "${seed}" =~ ^[0-9]+$ ]]; then
    printf '%s\n' 'Seed must be a non-negative integer.' >&2
    exit 2
fi
: "${GAR_ACCOUNT:?Set the Slurm account from your working H100 job}"
command -v sbatch >/dev/null
mkdir -p -- "${GAR_RUNS_ROOT}/slurm"
cd -- "${GAR_PROJECT_ROOT}"

if [[ "${phase}" == check || "${phase}" == setup || "${phase}" == download ]]; then
    job_script=cluster/gpu_check.sbatch
    if [[ "${phase}" == setup ]]; then
        job_script=cluster/setup_gpu.sbatch
    elif [[ "${phase}" == download ]]; then
        : "${GAR_DATA_ROOT:?Set GAR_DATA_ROOT}"
        [[ -f "$(dirname -- "${GAR_DATA_ROOT}")/download-lock.json" ]]
        job_script=cluster/download_tracking.sbatch
    fi
    sbatch --account="${GAR_ACCOUNT}" --chdir="${GAR_PROJECT_ROOT}" \
        --output="${GAR_RUNS_ROOT}/slurm/%x-%j.out" \
        --error="${GAR_RUNS_ROOT}/slurm/%x-%j.err" "${job_script}"
    exit
fi

: "${GAR_DATA_ROOT:?Set GAR_DATA_ROOT to the extracted tracking root}"
: "${GAR_OSL_ROOT:?Set GAR_OSL_ROOT to the pinned OpenSportsLib checkout}"
expected_revision=b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68
actual_revision="$(git -C "${GAR_OSL_ROOT}" rev-parse HEAD)"
if [[ "${actual_revision}" != "${expected_revision}" ]]; then
    printf '%s\n' "OpenSportsLib revision mismatch: ${actual_revision}" >&2
    exit 2
fi
if [[ -n "$(git -C "${GAR_OSL_ROOT}" status --porcelain --untracked-files=no)" ]]; then
    printf '%s\n' 'OpenSportsLib has tracked changes; use a clean reference checkout.' >&2
    exit 2
fi

# Prepare and validate inputs before allocating GPU time. Each run is isolated.
run_dir="$(mktemp -d "${GAR_RUNS_ROOT}/${phase}-s${seed}-XXXXXXXX")"
"${GAR_PYTHON}" scripts/prepare_tracking_run.py \
    --data-root "${GAR_DATA_ROOT}" --run-dir "${run_dir}" \
    --seed "${seed}" --phase "${phase}"
time_limit=03:00:00
if [[ "${phase}" == smoke ]]; then
    time_limit=00:30:00
fi
sbatch --account="${GAR_ACCOUNT}" --chdir="${GAR_PROJECT_ROOT}" \
    --job-name="gar-${phase}-s${seed}" --time="${time_limit}" \
    --output="${GAR_RUNS_ROOT}/slurm/%x-%j.out" \
    --error="${GAR_RUNS_ROOT}/slurm/%x-%j.err" \
    cluster/train_tracking.sbatch "${run_dir}"
printf 'Run directory: %s\n' "${run_dir}"
