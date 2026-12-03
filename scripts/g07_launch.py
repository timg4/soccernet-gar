"""Technical launch bridge: LF Slurm scripts, frozen G07 science unchanged."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import opponent_experiment as experiment

def redirected(args):
    return [a.replace('cluster/opponent_experiment.sbatch','cluster/opponent_experiment_r2.sbatch').replace('cluster/opponent_experiment_cpu.sbatch','cluster/opponent_experiment_cpu_r2.sbatch') for a in args]

def start(plan):
    p=experiment.load(plan);root=Path(p['run_root'])
    with (root/'launch-r2-claim.json').open('x') as f:json.dump(dict(plan_sha256=experiment.sha256(plan)),f)
    assert all(not (root/'probe'/f's42-f0-{mode}/started.json').exists() for mode in experiment.REDUCTIONS)
    jid=experiment.submit(['--time=00:15:00','--output='+str(root/'probe-r2-%j.out'),'cluster/opponent_experiment.sbatch','probe',str(plan)])
    record=dict(status='PROBE_SUBMITTED',plan=str(plan),plan_sha256=experiment.sha256(plan),probe_job=jid,run_root=str(root))
    experiment.write(experiment.REPORT/'ACTIVE_EXECUTION.json',record)
    gate=experiment.submit(['--dependency=afterok:'+jid,'--output='+str(root/'gate-r2-%j.out'),'cluster/opponent_experiment_cpu.sbatch','continue',str(plan)])
    record['continuation_job']=gate;experiment.write(experiment.REPORT/'ACTIVE_EXECUTION.json',record);print(json.dumps(record,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['start','continue','summary']);parser.add_argument('plan',type=Path);a=parser.parse_args()
    original=experiment.submit;experiment.submit=lambda args:original(redirected(args))
    if a.command=='start':start(a.plan.resolve())
    elif a.command=='continue':experiment.advance(a.plan.resolve())
    else:experiment.summarize(a.plan.resolve())
