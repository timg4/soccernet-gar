"""Once-only explicitly approved G08 descriptive analysis; CPU only, no fitting."""
from pathlib import Path
import sys,json,hashlib,zipfile
ROOT=Path('/home/tg12829/sngar');sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    report=ROOT/'reports/GNN/G08';analysis=report/'DESCRIPTIVE';analysis.mkdir(exist_ok=True)
    stage=ROOT/'g08-descriptive-stage-20261103.zip'
    with zipfile.ZipFile(stage) as z:
        names={'reports/GNN/G08/DESCRIPTIVE_APPROVAL.json','reports/GNN/G08/DESCRIPTIVE/plan-20261103.json','reports/GNN/G08/DESCRIPTIVE/source-20261103.zip'}
        assert set(z.namelist())==names and len(z.namelist())==len(names)
        for n in names:assert not (ROOT/n).exists(),n
        for n in names:(ROOT/n).write_bytes(z.read(n))
    a=read(analysis/'plan-20261103.json');approval=report/'DESCRIPTIVE_APPROVAL.json';consent=read(approval)
    assert consent['approved'] is True and consent['scope']=='G08 existing six runs, descriptive only, no adoption or new fits'
    assert sha(approval)==a['approval_sha256'] and sha(Path(__file__))==a['launcher_sha256']
    assert sha(report/'plan-20261103.json')==a['original_plan_sha256']=='7013d6d4ad5ee8681890bf832e2893123843bb67f6dfa14c31e925d2a210c59e'
    assert sha(ROOT/'scripts/readout_descriptive_summary.py')==a['program_sha256']=='c41e79e9512448f9d41e55d4af2060f0176ccbbf80eb8420de97f8bdf79bea76'
    assert sha(analysis/'source-20261103.zip')==a['source_archive_sha256']
    with zipfile.ZipFile(analysis/'source-20261103.zip') as z:
        for n,h in a['analysis_sources'].items():assert sha(ROOT/n)==h==hashlib.sha256(z.read(n)).hexdigest(),n
    from readout_experiment import load,validate
    p=load(report/'plan-20261103.json');run=Path(p['run_root'])
    assert not (run/'summary.json').exists() and not (run/'summary-descriptive.json').exists()
    assert sha(run/'export-20261103.tar.gz')==a['evidence_archive_sha256']=='9d95b9001b886a607c7d90b7dbd80fb13147436403516ad51df12c331dec34d8'
    manifest=run/'export-manifest-20261103.json';assert sha(manifest)==a['evidence_manifest_sha256'];files=read(manifest)['files']
    repair=read(report/'technical-repair-20261103.json')
    assert sha(report/'technical-repair-20261103.json')==a['technical_repair_sha256']
    for n,h in repair['sources'].items():assert sha(ROOT/n)==h,n
    protocol=read(Path(p['protocol_path']));assert sha(Path(protocol['source']['path']))==protocol['source']['sha256']
    for fold in range(3):
        for mode in ['uniform','attention']:
            folder=run/'full'/f's42-f{fold}-{mode}';validate(folder);r=read(folder/'result.json');assert r['complete'] and r['replay']['passed']
            for n in ['result.json','started.json','manifest-audit.json','config.yaml','replay-check.json','assessment-frozen.json','probabilities.npz','native-selection-proof.json']:
                assert sha(folder/n)==files[f'{folder.name}/{n}']['sha256']
            for n,key in [('checkpoint.pt','checkpoint'),('native-checkpoint.pt','native_checkpoint'),('inner-history.json','historical_predictions')]:
                assert sha(Path(r[key]))==files[f'{folder.name}/{n}']['sha256']
    with (analysis/'analysis-claim.json').open('x') as f:json.dump(dict(analysis_plan_sha256=sha(analysis/'plan-20261103.json'),approval_sha256=sha(approval),training=False),f)
    from readout_descriptive_summary import summarize
    summarize(report/'plan-20261103.json')
    result=read(run/'summary-descriptive.json');assert result['complete'] and result['exploratory_only'] and not result['original_control_identity_met'] and not result['criterion_met'] and not result['automatic_adoption']
    for n,h in p['source_hashes'].items():assert sha(ROOT/n)==h,n
    print(json.dumps(dict(summary_sha256=sha(run/'summary-descriptive.json'),analysis_plan_sha256=sha(analysis/'plan-20261103.json'),training=False),indent=2))
if __name__=='__main__':main()
