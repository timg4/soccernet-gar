"""Enqueue exactly one replacement fit after a fully verified capture probe."""
import argparse
import json
from pathlib import Path
import subprocess
from aggregation_recovery import load_plan,prepare,read
from prepare_tracking_run import sha256


def main(path):
    p,parent=load_plan(path);root=Path(p['run_root']);probe=root/'probe/fold-1-completed';result=read(probe/'result.json')
    assert result['complete'] and result['probe_passed'] and result['epoch']==1 and not result['outer_assessment_performed']
    assert result['recovery_plan_sha256']==sha256(path) and result['initial_state_sha256']==p['initial_state_sha256']
    assert result['parameters']==180510 and result['replay']['passed']
    assert sha256(Path(result['checkpoint']))==result['checkpoint_sha256']
    gate=read(probe/'validation-replay/recovery-gate.json');assert gate['passed'] and gate['snapshot_vs_new_history']['passed']
    with (root/'full-submission-claimed.json').open('x') as f:json.dump(dict(plan_sha256=sha256(path)),f)
    run=prepare(path,'full')
    jid=subprocess.check_output(['sbatch','--parsable','--account=p201484','--output='+str(root/'full-%j.out'),
                                  'cluster/aggregation_recovery.sbatch',str(run)],text=True).strip().split(';')[0]
    record=dict(plan_sha256=sha256(path),full_job=jid,replacement_run=str(run),summary_job=None)
    (root/'full-jobs.json').write_text(json.dumps(record,indent=2))
    summary=subprocess.check_output(['sbatch','--parsable','--account=p201484','--dependency=afterok:'+jid,
            '--output='+str(root/'summary-%j.out'),'cluster/summarize_aggregation_recovery.sbatch',p['original_plan'],str(path)],text=True).strip().split(';')[0]
    record['summary_job']=summary;(root/'full-jobs.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True)
    main(p.parse_args().plan.resolve())
