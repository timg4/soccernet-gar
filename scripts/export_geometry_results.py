"""Export completed G06 evidence only; never modify frozen experiment programs."""
from pathlib import Path
import json,hashlib,tarfile

ROOT=Path('/home/tg12829/sngar')
RUN=Path('/data/fs201484/tg12829/sngar-runs/g06-geometry-20261102-r1')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    plan=ROOT/'reports/GNN/G06/plan-20261102.json';p=read(plan)
    assert sha(plan)=='e3093bb2635e400fd50ec9ba939065cbe6c9ff09f3183d530757dfdf04bec052'
    summary=read(RUN/'summary.json');assert summary['complete']
    files={'plan.json':plan,'source.zip':Path(p['source_archive']),'summary.json':RUN/'summary.json',
           'protocol.json':Path(p['protocol_path']),'role-audit.json':Path(p['role_audit'])}
    protocol=read(files['protocol.json']);files['source-train.json']=Path(protocol['source']['path'])
    for name,h in p['source_hashes'].items():assert sha(ROOT/name)==h
    for f in range(3):
        for role in ('train','valid','assessment'):files[f'manifests/fold-{f}-{role}.json']=Path(protocol['folds'][f]['splits'][role]['path'])
    for run in map(Path,(RUN/'full-ledger.txt').read_text().splitlines()):
        r=read(run/'result.json');assert r['complete'] and r['replay']['passed']
        assert sha(Path(r['checkpoint']))==r['checkpoint_sha256'] and sha(run/'probabilities.npz')==r['probabilities_sha256']
        for name in ['result.json','started.json','manifest-audit.json','config.yaml','replay-check.json','assessment-frozen.json','probabilities.npz']:
            files[f'{run.name}/{name}']=run/name
        files[f'{run.name}/checkpoint.pt']=Path(r['checkpoint'])
        files[f'{run.name}/inner-history.json']=Path(r['historical_predictions'])
        files[f'{run.name}/native-checkpoint.pt']=Path(r['native_checkpoint'])
    files['integration.json']=Path(p['integration'])
    for name,h in p['controls']['hashes'].items():
        path=Path(name);assert sha(path)==h
        if path.name=='probabilities.npz':target='controls/'+path.parent.name+'.npz'
        elif path.name.startswith('plan-'):target='controls/plan.json'
        else:target='controls/'+path.name
        files[target]=path
    target=RUN/'export-20261102.tar.gz';manifest=RUN/'export-manifest-20261102.json'
    assert not target.exists() and not manifest.exists()
    content={n:dict(sha256=sha(v),bytes=v.stat().st_size) for n,v in files.items()}
    manifest.write_text(json.dumps(dict(files=content,plan_sha256=sha(plan)),indent=2))
    with tarfile.open(target,'x:gz') as tar:
        for n,v in sorted(files.items()):tar.add(v,arcname=n,recursive=False)
        tar.add(manifest,arcname='export-manifest.json')
    print(json.dumps(dict(path=str(target),sha256=sha(target),bytes=target.stat().st_size,files=len(files))))
if __name__=='__main__':main()
