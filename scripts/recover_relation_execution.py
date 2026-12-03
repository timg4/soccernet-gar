"""One-shot repair of six R01 tasks that failed before Python was launched.

Uses the existing frozen plan and unstarted run directories. No new model,
research parameters, training manifests, source programs, or scores are changed.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess

from prepare_relation_run import read_plan, validate_r01
from prepare_tracking_run import PROJECT_ROOT, sha256


def submit(args):
    # A CPU continuation can export a node-specific binding mask. Do not inherit it.
    env={k:v for k,v in os.environ.items() if not k.startswith(('SLURM_CPU_BIND','SRUN_CPU_BIND','SBATCH_CPU_BIND'))}
    r=subprocess.run(['sbatch','--parsable',*args],env=env,text=True,capture_output=True,check=True)
    job=r.stdout.strip().split(';')[0]
    if not job.isdigit():
        raise ValueError('Unrecognized Slurm response: '+r.stdout)
    return job


def recover(intent_path,expected_sha):
    if sha256(intent_path)!=expected_sha:
        raise ValueError('Recovery intent changed')
    intent=json.loads(intent_path.read_text())
    record=intent_path.with_name('replacement-jobs.json')
    with intent_path.with_name('recovery.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        if record.exists():
            raise ValueError('Recovery already attempted; never submit duplicates')
        plan_path=Path(intent['plan'])
        if sha256(plan_path)!=intent['plan_sha256']:
            raise ValueError('Frozen scientific plan changed')
        plan,_=read_plan(plan_path)
        if sha256(Path(plan['source_archive']))!=plan['source_archive_sha256']:
            raise ValueError('Frozen source archive changed')
        for rel,expected in intent['repair_source_sha256'].items():
            if sha256(PROJECT_ROOT/rel)!=expected:
                raise ValueError('Repair source changed: '+rel)
        probe_path=Path(intent['hardware_proof'])
        probe=json.loads(probe_path.read_text())
        if not probe['passed'] or probe['requested_srun_binding']!='cores' or probe['cuda_devices']!=1 or probe['training'] or probe['data_read']:
            raise ValueError('Hardware startup check failed')
        if not 1<=len(probe['cpu_affinity'])<=44:
            raise ValueError('Unexpected single-GPU CPU affinity footprint')
        if probe['script_sha256']!=intent['repair_source_sha256']['scripts/check_gpu_binding.py']:
            raise ValueError('Startup proof checked a different program')
        chain=json.loads(intent_path.with_name('execution-chain.json').read_text())
        if probe['job_id']!=chain['probe_job_id']:
            raise ValueError('Startup proof comes from a different job')
        ledger=Path(intent['ledger'])
        if sha256(ledger)!=intent['ledger_sha256']:
            raise ValueError('Existing run ledger changed')
        paths=[Path(s) for s in ledger.read_text().splitlines()]
        if len(paths)!=6 or len(set(paths))!=6:
            raise ValueError('Exactly six distinct existing runs required')
        seen=set()
        for run in paths:
            audit,_=validate_r01(run)
            seen.add((audit['fold'],audit['variant']))
            if sorted(str(f.relative_to(run)) for f in run.rglob('*') if f.is_file())!=['config.yaml','manifest-audit.json']:
                raise ValueError('Run already started or unexpected artifacts: '+str(run))
            for name,expected in intent['run_input_sha256'][str(run)].items():
                if sha256(run/name)!=expected:
                    raise ValueError('Prepared run changed')
        if seen!={(fold,mode) for fold in range(3) for mode in ('pointwise','temporal')}:
            raise ValueError('Different fold/variant coverage')
        old=subprocess.check_output(['sacct','-n','-X','-P','-j','1884914','--format=JobID,State,ExitCode'],text=True)
        old_rows=[r.split('|') for r in old.splitlines() if r.strip()]
        if len(old_rows)!=6 or any(r[1]!='FAILED' or r[2]!='192:0' for r in old_rows):
            raise ValueError('Original array is not the six known startup failures')
        if intent['full_time_limit']!='02:59:00' or intent['array']!='0-5%2':
            raise ValueError('Resource bounds changed')
        if plan['resources']!={'full_runs':6,'gpus_per_run':1,'max_concurrent_gpus':2,'max_hours_per_full_run':3,'max_total_full_gpu_hours':18}:
            raise ValueError('Different original resource authorization')
        # Count original failures and earlier hardware probes in the same cap.
        if 6*179*60+60+intent['original_full_elapsed_seconds']+intent.get('prior_hardware_probe_elapsed_seconds',0)>18*3600:
            raise ValueError('Original full-comparison GPU budget exceeded')
        status=dict(status='validated_before_submission',plan=str(plan_path),plan_sha256=intent['plan_sha256'],
                    intent_sha256=expected_sha,original_array_job_id='1884914',ledger=str(ledger),
                    hardware_proof=str(probe_path),hardware_proof_sha256=sha256(probe_path),
                    same_six_unstarted_runs=True,scientific_plan_changed=False,
                    replacement_array_job_id=None,summary_job_id=None)
        with record.open('x') as f:json.dump(status,f,indent=2)
        root=os.environ['GAR_RUNS_ROOT']; account=os.environ['GAR_ACCOUNT']
        array_job=submit([f'--account={account}',f'--chdir={PROJECT_ROOT}',
                          '--array=0-5%2','--time=02:59:00',
                          f'--output={root}/slurm/%x-%A_%a.out',f'--error={root}/slurm/%x-%A_%a.err',
                          str(PROJECT_ROOT/'cluster/relations_binding_fixed.sbatch'),str(ledger)])
        status.update(status='array_submitted',replacement_array_job_id=array_job)
        record.write_text(json.dumps(status,indent=2))
        summary_job=submit([f'--account={account}',f'--chdir={PROJECT_ROOT}',f'--dependency=afterok:{array_job}',
                            f'--output={root}/slurm/%x-%j.out',f'--error={root}/slurm/%x-%j.err',
                            str(PROJECT_ROOT/'cluster/summary_binding_fixed.sbatch'),str(plan_path),str(ledger),intent['summary']])
        status.update(status='array_and_summary_submitted',summary_job_id=summary_job)
        record.write_text(json.dumps(status,indent=2))
        print(json.dumps(status,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--intent',type=Path,required=True)
    p.add_argument('--expected-sha256',required=True)
    a=p.parse_args()
    recover(a.intent.resolve(),a.expected_sha256)
