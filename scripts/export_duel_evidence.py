"""Export complete successful G09 results; never start/repeat model execution."""
from pathlib import Path
import json
import tarfile
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from prepare_tracking_run import sha256

def main(plan):
    from duel_experiment import load,read,write
    p=load(plan);root=Path(p['run_root']);assert read(root/'summary.json')['complete']
    files={'plan.json':plan,'source.zip':Path(p['source_archive']),'summary.json':root/'summary.json',
           'protocol.json':Path(p['protocol_path']),'role-audit.json':Path(p['role_audit']),
           'integration-cpu.json':Path(p['integration']),'independent-cpu-check.json':Path(p['independent_cpu_check']),
           'gpu-identity.json':root/'gpu-identity.json','ledger.txt':root/'full-ledger.txt',
           'pooled-probabilities.npz':root/'pooled-probabilities.npz','pooled-decisions.json':root/'pooled-decisions.json',
           'submissions.jsonl':root/'submissions.jsonl'}
    protocol=read(p['protocol_path']);files['source-train.json']=Path(protocol['source']['path'])
    for fold in range(3):
        for role in ['train','valid','assessment']:files[f'manifests/fold-{fold}-{role}.json']=Path(protocol['folds'][fold]['splits'][role]['path'])
    for phase in ['probe','full']:
        for run in sorted((root/phase).iterdir()):
            if not run.is_dir():continue
            r=read(run/'result.json');assert r['complete'] and r['replay']['passed']
            assert sha256(Path(r['checkpoint']))==r['checkpoint_sha256']
            prefix=f'{phase}/{run.name}'
            names=['result.json','started.json','manifest-audit.json','config.yaml','replay-check.json','native-selection-proof.json','training-history-index.json','inner-replay.json']
            if phase=='full':names+=['assessment-frozen.json','probabilities.npz']
            for name in names:files[f'{prefix}/{name}']=run/name
            files[f'{prefix}/checkpoint.pt']=Path(r['checkpoint'])
            files[f'{prefix}/native-checkpoint.pt']=Path(r['native_checkpoint'])
            files[f'{prefix}/inner-history.json']=Path(r['historical_predictions'])
            for history in sorted(Path(r['native_checkpoint']).parent.parent.glob('*/predictions_valid_epoch_*.json')):
                files[f'{prefix}/inner-histories/{history.name}']=history
    for name,h in p['controls']['hashes'].items():
        path=Path(name);assert sha256(path)==h
        target='controls/'+(path.parent.name+'.npz' if path.name=='probabilities.npz' else 'plan.json' if path.name.startswith('plan-') else path.name)
        assert target not in files;files[target]=path
    for log in sorted(root.glob('*.out')):files['logs/'+log.name]=log
    archive=root/'export-20261110.tar.gz';manifest=root/'export-manifest-20261110.json'
    assert not archive.exists() and not manifest.exists()
    write(manifest,dict(plan_sha256=sha256(plan),files={name:dict(sha256=sha256(path),bytes=path.stat().st_size) for name,path in files.items()}))
    with tarfile.open(archive,'x:gz') as tar:
        for name,path in sorted(files.items()):tar.add(path,arcname=name,recursive=False)
        tar.add(manifest,arcname='export-manifest.json',recursive=False)
    print(json.dumps(dict(path=str(archive),sha256=sha256(archive),bytes=archive.stat().st_size,files=len(files))),flush=True)

if __name__=='__main__':main(Path(sys.argv[1]).resolve())
