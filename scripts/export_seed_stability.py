"""Export completed G05 evidence only; never modify frozen experiment programs."""
from pathlib import Path
import json,hashlib,tarfile

ROOT=Path('/home/tg12829/sngar')
RUN=Path('/data/fs201484/tg12829/sngar-runs/g05-seeds-20261101-r1')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    plan=ROOT/'reports/GNN/G05/plan-20261101.json';p=read(plan)
    assert sha(plan)=='a61929713b8e8471eb589e5de672a08a7acf035cebc0d9e8ccf946646a50b7e5'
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
    for name in ['scripts/g05_scheduler_launch.py','cluster/seed_stability_cpu_r2.sbatch']:
        files['launch/'+name]=ROOT/name
    target=RUN/'export-20261102.tar.gz';manifest=RUN/'export-manifest-20261102.json'
    assert not target.exists() and not manifest.exists()
    content={n:dict(sha256=sha(v),bytes=v.stat().st_size) for n,v in files.items()}
    manifest.write_text(json.dumps(dict(files=content,plan_sha256=sha(plan)),indent=2))
    with tarfile.open(target,'x:gz') as tar:
        for n,v in sorted(files.items()):tar.add(v,arcname=n,recursive=False)
        tar.add(manifest,arcname='export-manifest.json')
    print(json.dumps(dict(path=str(target),sha256=sha(target),bytes=target.stat().st_size,files=len(files))))
if __name__=='__main__':main()
