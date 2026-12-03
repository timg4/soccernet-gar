"""Freeze and enqueue one technical probe, then a gated single-fold recovery."""
import argparse
import json
from pathlib import Path
import subprocess
from aggregation_recovery import freeze,prepare,read
from prepare_tracking_run import sha256


def start(specification):
    spec=read(specification);root=Path(spec['run_root']);root.mkdir(parents=True,exist_ok=True)
    claim=root/'submission-claimed.json'
    with claim.open('x') as f:json.dump(dict(status='PREFLIGHT_STARTED',specification_sha256=sha256(specification)),f)
    plan=specification.with_name('plan-20261031.json');freeze(specification,plan)
    probe=prepare(plan,'probe')
    jid=subprocess.check_output(['sbatch','--parsable','--account=p201484','--time=00:05:00','--output='+str(root/'probe-%j.out'),
                                  'cluster/aggregation_recovery.sbatch',str(probe)],text=True).strip().split(';')[0]
    record=dict(status='PROBE_SUBMITTED',plan=str(plan),plan_sha256=sha256(plan),probe_job=jid,continuation_job=None,run_root=str(root))
    claim.write_text(json.dumps(record,indent=2));(specification.parent/'ACTIVE_EXECUTION.json').write_text(json.dumps(record,indent=2))
    gate=subprocess.check_output(['sbatch','--parsable','--account=p201484','--dependency=afterok:'+jid,'--output='+str(root/'gate-%j.out'),
                                   'cluster/continue_aggregation_recovery.sbatch',str(plan)],text=True).strip().split(';')[0]
    record['continuation_job']=gate;claim.write_text(json.dumps(record,indent=2))
    (specification.parent/'ACTIVE_EXECUTION.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--specification',type=Path,required=True)
    start(p.parse_args().specification.resolve())
