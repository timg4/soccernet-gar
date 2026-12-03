"""Continue only the unexecuted frozen freeze tail after restoring exact metadata."""
from pathlib import Path
import ast,json,hashlib,zipfile,sys
ROOT=Path('/home/tg12829/sngar');sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    import yaml
    import final_g04 as m
    m.environment();assert not m.PLAN.exists() and not (m.REPORT/'ACTIVE_EXECUTION.json').exists()
    assert (m.RUN/'freeze-claim.json').exists() and not (m.RUN/'probe').exists()
    source=m.REPORT/'source-20261103.zip';assert sha(source)=='221763abdfa41f9351de82d580f42dd5a01598bfc42fc2a5d9130e249e9ae965'
    with zipfile.ZipFile(source) as z:
        names=set(z.namelist())
        for n in names:assert sha(ROOT/n)==hashlib.sha256(z.read(n)).hexdigest(),n
    original=Path('/data/fs201484/tg12829/sngar-runs/submission-e01-s42-20261027-r2/candidate-freeze.json')
    assert sha(original)=='2ff49e8b584b98023371eb42e5232b17541d2894a80a3b91d4ce3f71bd651486'
    target=ROOT/'reports/SUBMISSION/E01-s42-r2/candidate-freeze.json';assert not target.exists();target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(original.read_bytes());assert sha(target)==sha(original)
    cfg=yaml.safe_load((m.SUMRUN/'config.yaml').read_text());assert sha(m.SUMRUN/'config.yaml')==m.SUMCFG and sha(m.SUM)==m.SUMSHA
    manifests={r:m.read_manifest(Path(cfg['DATA']['common']['splits'][r]['annotation_path'])) for r in ['train','valid']}
    old=m.read(m.SUMRUN/'manifest-audit.json')
    for r in ['train','valid']:assert manifests[r][1]['sha256']==old[r]['sha256']
    with (m.RUN/'metadata-resume-claim.json').open('x') as f:json.dump(dict(source_archive_sha256=sha(source),metadata_sha256=sha(target),no_job_previously_submitted=True),f)
    function=next(n for n in ast.parse((ROOT/'scripts/final_g04.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='freeze')
    index=next(i for i,n in enumerate(function.body) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='frozen')
    tail=ast.Module(body=function.body[index:],type_ignores=[])
    proof=dict(passed=True,scope='Resume original unexecuted freeze tail only; no existing source/archive rewrite',original_source_archive_sha256=sha(source),source_program_sha256=sha(ROOT/'scripts/final_g04.py'),executed_tail_ast_sha256=hashlib.sha256(ast.dump(tail,include_attributes=False).encode()).hexdigest(),launcher_sha256=sha(Path(__file__)),restored_metadata_sha256=sha(target),original_manifest_audit_sha256=sha(m.SUMRUN/'manifest-audit.json'),training_started_before_resume=False)
    m.write(m.REPORT/'technical-metadata-resume-20261103.json',proof)
    scope=dict(vars(m));scope.update(cfg=cfg,manifests=manifests,source=source,names=names,cpu=m.REPORT/'integration-cpu-20261103.json',hist=m.SUM.parent.parent/'65/predictions_valid_epoch_65.json')
    exec(compile(tail,str(ROOT/'scripts/final_g04.py'),'exec'),scope,scope)
if __name__=='__main__':main()
