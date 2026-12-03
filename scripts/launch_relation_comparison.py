"""One-shot Slurm continuation: successful smoke proof -> six fixed R01 runs.

Execution orchestration only. Frozen scientific programs and plan are checked,
never edited. File lock and exclusive ledgers prevent duplicate submission.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile

from prepare_relation_run import read_plan, prepare_r01, validate_r01
from prepare_tracking_run import PROJECT_ROOT, sha256
from summarize_relations import smoke_success


def submit(arguments):
    completed = subprocess.run(['sbatch', '--parsable', *arguments], check=True, capture_output=True, text=True)
    job = completed.stdout.strip().split(';')[0]
    if not job.isdigit():
        raise ValueError('Unrecognized Slurm job identity: ' + completed.stdout)
    return job


def launch(plan_path, expected_sha, smoke_ledger, proof_path, full_ledger, summary):
    if sha256(plan_path) != expected_sha:
        raise ValueError('Different authorized frozen plan')
    plan, _ = read_plan(plan_path)
    if plan['resources'] != {'full_runs': 6, 'gpus_per_run': 1, 'max_concurrent_gpus': 2,
            'max_hours_per_full_run': 3, 'max_total_full_gpu_hours': 18}:
        raise ValueError('Different resource authorization')
    if sha256(Path(plan['source_archive'])) != plan['source_archive_sha256']:
        raise ValueError('Changed frozen source archive')
    record_path = full_ledger.with_suffix('.jobs.json')
    with full_ledger.with_suffix('.launch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if full_ledger.exists() or record_path.exists():
            raise ValueError('Comparison already prepared/submitted; never duplicate')
        smoke_success(plan_path, smoke_ledger, proof_path)
        runs_root = Path(os.environ['GAR_RUNS_ROOT'])
        account = os.environ['GAR_ACCOUNT']
        lines = []
        for fold in range(3):
            for variant in ('pointwise', 'temporal'):
                run = Path(tempfile.mkdtemp(prefix=f'r01-r2-f{fold}-{variant}-s42-', dir=runs_root))
                prepare_r01(plan_path, fold, variant, 'full', run, proof_path)
                validate_r01(run)
                lines.append(str(run))
        with full_ledger.open('x') as stream:
            stream.write('\n'.join(lines) + '\n')
        full_job = submit([f'--account={account}', f'--chdir={PROJECT_ROOT}', '--array=0-5%2', '--time=03:00:00',
            f'--output={runs_root}/slurm/%x-%A_%a.out', f'--error={runs_root}/slurm/%x-%A_%a.err',
            str(PROJECT_ROOT / 'cluster/relations.sbatch'), str(full_ledger)])
        record = {'plan': str(plan_path), 'plan_sha256': expected_sha, 'full_array_job_id': full_job,
            'launcher_job_id': os.environ.get('SLURM_JOB_ID'), 'full_ledger': str(full_ledger),
            'smoke_proof': str(proof_path), 'smoke_proof_sha256': sha256(proof_path),
            'launcher_sha256': sha256(Path(__file__)), 'summary': str(summary), 'summary_job_id': None,
            'max_concurrent_h100': 2, 'max_total_full_h100_hours': 18}
        with record_path.open('x') as stream:
            json.dump(record, stream, indent=2)
        summary_job = submit([f'--account={account}', f'--chdir={PROJECT_ROOT}', f'--dependency=afterok:{full_job}',
            f'--output={runs_root}/slurm/%x-%j.out', f'--error={runs_root}/slurm/%x-%j.err',
            str(PROJECT_ROOT / 'cluster/summarize_relations.sbatch'), str(plan_path), str(full_ledger), str(summary)])
        record['summary_job_id'] = summary_job
        record_path.write_text(json.dumps(record, indent=2))
        print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'smoke-ledger', 'smoke-proof', 'full-ledger', 'summary'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--expected-plan-sha256', required=True)
    a = p.parse_args()
    launch(a.plan.resolve(), a.expected_plan_sha256, a.smoke_ledger.resolve(), a.smoke_proof.resolve(),
           a.full_ledger.resolve(), a.summary.resolve())
