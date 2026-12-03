"""Archive completed D10 results and immutable provenance; no media or fitting."""
from pathlib import Path
import hashlib,json,subprocess,zipfile
ROOT=Path('/home/tg12829/sngar');REPORT=ROOT/'reports/GNN/ZEITANKER_2026-11-09'
RUN=Path('/data/fs201484/tg12829/sngar-runs/d10-anchor-audit-20261109-r1');DONE=RUN/'schema-continuation-r1'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main():
    plan=read(REPORT/'plan-20261109.json');result=read(DONE/'result.json');assert result['complete'] and result['plan_sha256']==sha(REPORT/'plan-20261109.json')
    files={'run/'+p.relative_to(RUN).as_posix():p for p in RUN.rglob('*') if p.is_file()}
    files.update({'report/'+p.relative_to(REPORT).as_posix():p for p in REPORT.rglob('*') if p.is_file()})
    for name,h in plan['sources'].items():assert sha(ROOT/name)==h;files['source/'+name]=ROOT/name
    for meta in ['technical-path-repair-20261109.json','technical-schema-repair-20261109.json']:
        for name,h in read(REPORT/meta)['technical_sources'].items():assert sha(ROOT/name)==h;files['technical-source/'+name]=ROOT/name
    source=Path(plan['source_manifest']);assert sha(source)==plan['source_manifest_sha256'];files['source-train.json']=source
    for r in result['models']:assert sha(DONE/r['trace_file'])==r['trace_sha256'] and r['original_class_mismatches']==0
    accounting=subprocess.check_output(['sacct','-j','1926878,1926882','--format=JobID,State,ExitCode,Elapsed,Start,End','-P'],text=True)
    assert '1926882|COMPLETED|0:0|00:00:28|' in accounting
    inventory={n:dict(sha256=sha(p),bytes=p.stat().st_size,native_source=str(p)) for n,p in sorted(files.items())}
    target=RUN.parent/'d10-anchor-evidence-20261109.zip'
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
        for name,p in sorted(files.items()):z.write(p,name)
        z.writestr('evidence-manifest.json',json.dumps(inventory,indent=2));z.writestr('job-accounting.txt',accounting)
    print(json.dumps(dict(archive=str(target),sha256=sha(target),bytes=target.stat().st_size,files=len(files)),indent=2),flush=True)
if __name__=='__main__':main()
