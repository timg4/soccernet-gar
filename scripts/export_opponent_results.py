"""Read-only export of original G07 and explicitly authorized native recovery."""
from pathlib import Path
import json, hashlib, tarfile

ROOT=Path('/home/tg12829/sngar')
RUN=Path('/data/fs201484/tg12829/sngar-runs/g07-recovery-20261102-r1')
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    plan=ROOT/'reports/GNN/G07/plan-20261102.json'; p=read(plan)
    rpfile=ROOT/'reports/GNN/G07/RECOVERY/plan-20261102.json'; rp=read(rpfile)
    assert sha(plan)=='c1620783c1f980a988fab1d8ec16ab882aa098638c11069e2c9a262adce814cb'
    assert sha(rpfile)=='6f52a9512ed6ef804b739a6077e225a285f5cbbb5ae98f2d6ce5466b1a14a994'
    assert read(RUN/'summary.json')['complete']
    files={'plan.json':plan,'source.zip':Path(p['source_archive']), 'summary.json':RUN/'summary.json',
           'recovery-plan.json':rpfile,'recovery-source.zip':Path(rp['source_archive']),
           'protocol.json':Path(p['protocol_path']),'role-audit.json':Path(p['role_audit']),
           'integration.json':Path(p['integration'])}
    protocol=read(files['protocol.json']); files['source-train.json']=Path(protocol['source']['path'])
    for n,h in p['source_hashes'].items(): assert sha(ROOT/n)==h,n
    for n,h in rp['sources'].items(): assert sha(ROOT/n)==h,n
    for f in range(3):
        for role in ('train','valid','assessment'):
            files[f'manifests/fold-{f}-{role}.json']=Path(protocol['folds'][f]['splits'][role]['path'])
    for cell,folder in rp['cells'].items():
        run=Path(folder); r=read(run/'result.json'); assert r['complete'] and r['replay']['passed']
        assert sha(Path(r['checkpoint']))==r['checkpoint_sha256'] and sha(run/'probabilities.npz')==r['probabilities_sha256']
        for n in ['result.json','started.json','manifest-audit.json','config.yaml','replay-check.json','assessment-frozen.json','probabilities.npz']:
            files[f'{run.name}/{n}']=run/n
        for n,key in [('checkpoint.pt','checkpoint'),('inner-history.json','historical_predictions'),('native-checkpoint.pt','native_checkpoint')]:
            files[f'{run.name}/{n}']=Path(r[key])
        if r.get('recovery'):
            for n in ['inner-replay.json','recovery-gate.json']: files[f'{run.name}/{n}']=run/n
    for n,h in p['controls']['hashes'].items():
        path=Path(n); assert sha(path)==h
        target='controls/'+path.parent.name+'.npz' if path.name=='probabilities.npz' else ('controls/plan.json' if path.name.startswith('plan-') else 'controls/'+path.name)
        files[target]=path
    bound={}
    for i,(n,h) in enumerate(sorted(rp['artifacts'].items())):
        path=Path(n); assert sha(path)==h
        member=f'bound/{i:02d}-{path.name}'; bound[n]=member; files[member]=path
    mapping=RUN/'bound-artifact-map.json'; assert not mapping.exists(); mapping.write_text(json.dumps(bound,indent=2)); files['bound-artifact-map.json']=mapping
    diag=Path(p['run_root'])/'capture-diagnosis'
    for n in ['gpu-replays.json','inner-history-audit.json','inner-history-audit-control.json']:
        files['diagnosis/'+n]=diag/n
    for n in ['scripts/g07_launch.py','cluster/opponent_experiment_r2.sbatch','cluster/opponent_experiment_cpu_r2.sbatch']:
        files['technical-start/'+n]=ROOT/n
    target=RUN/'export-20261102.tar.gz'; manifest=RUN/'export-manifest-20261102.json'
    assert not target.exists() and not manifest.exists()
    content={n:dict(sha256=sha(v),bytes=v.stat().st_size) for n,v in files.items()}
    manifest.write_text(json.dumps(dict(files=content,plan_sha256=sha(plan),recovery_plan_sha256=sha(rpfile)),indent=2))
    with tarfile.open(target,'x:gz') as tar:
        for n,v in sorted(files.items()): tar.add(v,arcname=n,recursive=False)
        tar.add(manifest,arcname='export-manifest.json')
    print(json.dumps(dict(path=str(target),sha256=sha(target),bytes=target.stat().st_size,files=len(files))))
if __name__=='__main__': main()
