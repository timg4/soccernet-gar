"""Idempotence-protected G03 submission after native CPU integration and freezing."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from aggregation_experiment import read_specification, freeze, read_plan, prepare, VARIANTS
from prepare_tracking_run import sha256


def start(specification, osl_root):
    spec = read_specification(specification); root = Path(spec['run_root']); root.mkdir(parents=True, exist_ok=True)
    claim = root/'launch-claimed.json'
    # Exclusive claim before any side effect: a partially failed submission is never silently repeated.
    with claim.open('x') as f: json.dump(dict(status='NATIVE_PREFLIGHT_STARTED', specification_sha256=sha256(specification)), f, indent=2)
    integration = root/'integration.json'
    subprocess.run([sys.executable, 'scripts/check_aggregation_loader.py', '--specification', str(specification),
                    '--output', str(integration), '--osl-root', str(osl_root)], check=True)
    plan_path = specification.with_name('plan-2026-10-30.json')
    freeze(specification, integration, plan_path); read_plan(plan_path)
    runs = [prepare(plan_path, 0, variant, 'smoke') for variant in VARIANTS]
    ledger = root/'smoke-runs.txt'; ledger.write_text('\n'.join(map(str, runs))+'\n')
    jid = subprocess.check_output(['sbatch', '--parsable', '--account=p201484', '--time=00:05:00', '--output='+str(root/'smoke-%j.out'),
                                   'cluster/aggregation.sbatch', str(ledger)], text=True).strip().split(';')[0]
    record = dict(status='SMOKE_SUBMITTED', plan=str(plan_path), plan_sha256=sha256(plan_path), smoke_job=jid, continuation_job=None,
                  full_jobs_record=str(root/'full-jobs.json'), run_root=str(root))
    claim.write_text(json.dumps(record, indent=2)); (specification.parent/'ACTIVE_EXECUTION.json').write_text(json.dumps(record, indent=2))
    continuation = subprocess.check_output(['sbatch', '--parsable', '--account=p201484', '--dependency=afterok:'+jid,
                                           '--output='+str(root/'gate-%j.out'), 'cluster/continue_aggregation.sbatch', str(plan_path)], text=True).strip().split(';')[0]
    record['continuation_job'] = continuation; claim.write_text(json.dumps(record, indent=2))
    (specification.parent/'ACTIVE_EXECUTION.json').write_text(json.dumps(record, indent=2)); print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--specification', type=Path, required=True); p.add_argument('--osl-root', type=Path, required=True)
    a = p.parse_args(); start(a.specification.resolve(), a.osl_root.resolve())
