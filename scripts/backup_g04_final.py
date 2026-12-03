"""Read-only evidence export of the completed, already frozen G04 final pair."""
from pathlib import Path
import hashlib,json,subprocess,zipfile

ROOT=Path('/home/tg12829/sngar')
RUN=Path('/data/fs201484/tg12829/sngar-runs/g04-final-mean-20261103-r1')
REPORT=ROOT/'reports/DELIVERY/G04'
TARGET=RUN.parent/'g04-final-evidence-20261103.zip'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())

def main():
    p=read(REPORT/'plan-20261103.json')
    assert sha(REPORT/'plan-20261103.json')=='f2ca780774273df1b530e847c9b369f840dc349de3c267170757229534f30f49'
    assert sha(Path(p['source_archive']))=='221763abdfa41f9351de82d580f42dd5a01598bfc42fc2a5d9130e249e9ae965'
    result=read(RUN/'full/result.json');finished=read(RUN/'submission-check.json')
    assert result['complete'] and finished['complete'] and not finished['uploaded']
    files={f'run/{path.relative_to(RUN).as_posix()}':path for path in RUN.rglob('*') if path.is_file()}
    for name,h in p['sources'].items():
        path=ROOT/name;assert sha(path)==h,name;files['sources/'+name]=path
    for name,h in read(REPORT/'technical-probe-launch-20261103.json')['sources'].items():
        path=ROOT/name;assert sha(path)==h,name;files['technical-sources/'+name]=path
    for path in REPORT.rglob('*'):
        if path.is_file():files['reports/'+path.relative_to(REPORT).as_posix()]=path
    for role in ['train','valid']:
        path=Path(p[role]['path']);assert sha(path)==p[role]['sha256'];files[f'manifests/{role}.json']=path
    for path in [Path(p['sum_checkpoint']),Path(p['sum_history']),Path(p['sum_checkpoint']).parents[4]/'config.yaml']:
        assert sha(path)==p['artifacts'][str(path)];files['original-sum/'+path.name]=path
    stage=Path(p['existing_blind_stage'])
    for name in ['stage-complete.json','expected-ids.json','media-proof.json','inputs.json']:
        files['blind-stage-proofs/'+name]=stage/name
    files['original-sum/previous-prediction-only.zip']=Path(p['existing_sum_submission'])
    # Store all hashes and native job accounting with the archive; no input media,
    # event annotations, test ground truth or test sidecars are exported.
    inventory={n:dict(sha256=sha(path),bytes=path.stat().st_size,native_source=str(path)) for n,path in sorted(files.items())}
    accounting=subprocess.check_output(['sacct','-j','1906058,1906059','--format=JobID,State,ExitCode,Elapsed,Start,End','-P'],text=True)
    assert '1906058|COMPLETED|0:0|' in accounting and '1906059|COMPLETED|0:0|' in accounting
    with zipfile.ZipFile(TARGET,'x',zipfile.ZIP_DEFLATED,compresslevel=4,strict_timestamps=False) as z:
        for name,path in sorted(files.items()):z.write(path,name)
        z.writestr('evidence-manifest.json',json.dumps(inventory,indent=2))
        z.writestr('job-accounting.txt',accounting)
    print(json.dumps(dict(archive=str(TARGET),sha256=sha(TARGET),bytes=TARGET.stat().st_size,files=len(inventory),uncompressed_bytes=sum(v['bytes'] for v in inventory.values())),indent=2),flush=True)

if __name__=='__main__':main()
