"""Technical D10 continuation: resolve six Windows-serialized G04 input aliases."""
from pathlib import Path
import hashlib,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import temporal_anchor_audit as frozen
REPORT=ROOT/'reports/GNN/ZEITANKER_2026-11-09'
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main(command,expected):
    assert digest(frozen.PLAN)==expected
    repair=json.loads((REPORT/'technical-path-repair-20261109.json').read_text());assert repair['plan_sha256']==expected
    for name,h in repair['technical_sources'].items():assert digest(ROOT/name)==h
    p=json.loads(frozen.PLAN.read_text());mapping=repair['path_aliases']
    assert len(mapping)==6 and set(mapping)=={name for name in p['artifacts'] if '\\' in name}
    for old,new in mapping.items():
        assert new==old.replace('\\','/') and new.startswith('/data/fs201484/tg12829/sngar-runs/g04-fixed-mixture-20261031-r1/fold-')
        assert Path(new).is_absolute() and Path(new).name in ['probabilities.npz','result.json'] and digest(Path(new))==p['artifacts'][old]
    original=frozen.sha
    def exact_alias_sha(path):
        name=str(path)
        return original(Path(mapping[name])) if name in mapping else original(path)
    frozen.sha=exact_alias_sha
    if command=='run':return frozen.run(expected)
    assert command=='launch';frozen.validate(expected);frozen.environment();frozen.RUN.mkdir(parents=True,exist_ok=True)
    with (frozen.RUN/'launch-claim.json').open('x') as f:json.dump(dict(plan_sha256=expected,technical_repair_sha256=digest(REPORT/'technical-path-repair-20261109.json'),training=False),f)
    job=subprocess.check_output(['sbatch','--parsable','--account=p201484','--output='+str(frozen.RUN/'audit-%j.out'),'cluster/temporal_anchor_audit_r2.sbatch',expected],cwd=ROOT,text=True).strip().split(';')[0]
    assert job.isdigit();record=dict(status='CPU_AUDIT_SUBMITTED',job_id=job,plan_sha256=expected,run_root=str(frozen.RUN),technical_repair_sha256=digest(REPORT/'technical-path-repair-20261109.json'),training=False,gpu_jobs=0)
    frozen.write(REPORT/'ACTIVE_EXECUTION.json',record);print(json.dumps(record,indent=2),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
