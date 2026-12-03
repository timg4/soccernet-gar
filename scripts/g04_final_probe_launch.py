"""Technical probe launch: deterministic check subprocess, original training subprocess."""
from pathlib import Path
import sys,os,json,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import final_g04 as m
from prepare_tracking_run import sha256
def verify():
    r=m.read(m.REPORT/'technical-probe-launch-20261103.json')
    assert sha256(m.PLAN)==r['plan_sha256'] and sha256(Path(__file__))==r['sources']['scripts/g04_final_probe_launch.py']
    for n,h in r['sources'].items():assert sha256(ROOT/n)==h,n
    m.load();return r
def start():
    verify();assert not (m.RUN/'probe/started.json').exists() and not (m.RUN/'full-claim.json').exists()
    with (m.RUN/'probe-r2-claim.json').open('x') as f:json.dump(dict(plan_sha256=sha256(m.PLAN)),f)
    jid=m.submit(['--time=00:14:40','--output='+str(m.RUN/'probe-r2-%j.out'),'cluster/g04_final_probe_r2.sbatch'])
    state=dict(status='PROBE_R2_SUBMITTED',plan=str(m.PLAN),plan_sha256=sha256(m.PLAN),original_probe_job='1905953',cancelled_original_gate='1905954',probe_job=jid,run_root=str(m.RUN));m.write(m.REPORT/'ACTIVE_EXECUTION.json',state)
    gate=m.submit(['--dependency=afterok:'+jid,'--output='+str(m.RUN/'gate-r2-%j.out'),'cluster/g04_final_cpu.sbatch','continue'])
    state['continuation_job']=gate;m.write(m.REPORT/'ACTIVE_EXECUTION.json',state);print(json.dumps(state,indent=2),flush=True)
def run():
    verify();env=dict(os.environ);env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    subprocess.run([sys.executable,str(ROOT/'scripts/g04_deterministic_check.py')],cwd=ROOT,env=env,check=True)
    # This process never enabled the check-only flags or created a CUDA context.
    # The original runner initializes training using its unmodified settings.
    m.environment(True);m.load();m.train(True)
if __name__=='__main__':
    if sys.argv[1]=='start':start()
    elif sys.argv[1]=='probe':run()
    else:raise ValueError('Only technical probe launch is supported')
