"""Freeze and submit exactly three G04 CPU replays plus dependent summary."""
import argparse
import json
from pathlib import Path
import subprocess
from gin_mixture_plan import freeze,read,checked_plan
from prepare_tracking_run import sha256


def main(specification):
    spec=read(specification);root=Path(spec['run_root']);root.mkdir(parents=True,exist_ok=True)
    claim=root/'submission-claimed.json'
    with claim.open('x') as f:json.dump(dict(status='PREFLIGHT_STARTED',specification_sha256=sha256(specification)),f)
    plan=specification.with_name('plan-20261031.json');freeze(specification,plan);digest=sha256(plan)
    checked_plan(plan,digest)
    jid=subprocess.check_output(['sbatch','--parsable','--account=p201484','--array=0-2%2','--output='+str(root/'fold-%A_%a.out'),
                                  'cluster/gin_mixture.sbatch',str(plan),digest,str(root)],text=True).strip().split(';')[0]
    record=dict(status='CPU_REPLAYS_SUBMITTED',plan=str(plan),plan_sha256=digest,run_root=str(root),array_job=jid,summary_job=None,training=False,gpu_hours=0)
    claim.write_text(json.dumps(record,indent=2));(specification.parent/'ACTIVE_EXECUTION.json').write_text(json.dumps(record,indent=2))
    summary=subprocess.check_output(['sbatch','--parsable','--account=p201484','--dependency=afterok:'+jid,'--output='+str(root/'summary-%j.out'),
            'cluster/summary_gin_mixture.sbatch',str(plan),digest,str(root)],text=True).strip().split(';')[0]
    record['summary_job']=summary;claim.write_text(json.dumps(record,indent=2))
    (specification.parent/'ACTIVE_EXECUTION.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--specification',type=Path,required=True)
    main(p.parse_args().specification.resolve())
