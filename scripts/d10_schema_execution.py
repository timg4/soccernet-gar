"""Continue D10 after header-only loader failure, reusing the completed clocks."""
from pathlib import Path
from copy import deepcopy
import hashlib,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import temporal_anchor_audit as frozen
REPORT=ROOT/'reports/GNN/ZEITANKER_2026-11-09'
ORIGINAL=frozen.RUN
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def setup(expected):
    assert digest(frozen.PLAN)==expected
    repair=json.loads((REPORT/'technical-schema-repair-20261109.json').read_text());assert repair['plan_sha256']==expected
    for name,h in repair['technical_sources'].items():assert digest(ROOT/name)==h
    pathrepair=json.loads((REPORT/'technical-path-repair-20261109.json').read_text());p=json.loads(frozen.PLAN.read_text())
    mapping=pathrepair['path_aliases'];original_sha=frozen.sha
    for old,new in mapping.items():assert new==old.replace('\\','/') and digest(new)==p['artifacts'][old]
    frozen.sha=lambda path:original_sha(Path(mapping[str(path)])) if str(path) in mapping else original_sha(path)
    frozen.validate(expected);frozen.environment()
    assert digest(ORIGINAL/'clocks.json')==repair['completed_clock_sha256']
    assert not list(ORIGINAL.glob('**/*-trace.npz')) and not (ORIGINAL/'technical-check.json').exists() and not (ORIGINAL/'result.json').exists()
    clock=json.loads((ORIGINAL/'clocks.json').read_text());assert clock['complete'] and not clock['invalid_clock_ids'] and len(clock['records'])==850
    source=json.loads(Path(p['source_manifest']).read_text());header={k:deepcopy(v) for k,v in source.items() if k!='data'};assert 'labels' in header
    # The original six-column reader and every row remain unchanged. Restore
    # the original TRAIN header/schema required by OSL, with label-free rows.
    def write_with_header(path,document):
        if Path(path).name=='inputs.json':
            assert all(set(r)=={'id','inputs'} for r in document['data'])
            document={**header,'data':document['data']}
        frozen.write_original(path,document)
    frozen.write_original=frozen.write;frozen.write=write_with_header
    return repair,p,clock
def main(command,expected):
    repair,p,clock=setup(expected)
    if command=='preflight':
        selection=json.loads((REPORT/'selection.json').read_text());g04=json.loads(Path(p['g04_plan_path']).read_text());frozen.RUN=ORIGINAL/'schema-preflight'
        count=0
        for f in range(3):
            rows=[r for r in selection['technical'] if r['fold']==f]
            if rows:
                folder,cfg,ds=frozen.make_dataset(p,g04,f,rows,'technical');assert all(s.get('label') is None for s in ds.samples);count+=len(ds)
        assert count==3
        proof=dict(passed=True,clips=3,header_restored=True,rows_label_free=True,model_forward_calls=0,training=False,repair_sha256=digest(REPORT/'technical-schema-repair-20261109.json'))
        frozen.write_original(REPORT/'schema-preflight-check.json',proof);print(json.dumps(proof,indent=2),flush=True);return
    if command=='launch':
        assert json.loads((REPORT/'schema-preflight-check.json').read_text())['passed']
        with (ORIGINAL/'schema-continuation-claim.json').open('x') as f:json.dump(dict(plan_sha256=expected,original_job='1926878',original_elapsed_seconds=17,remaining_seconds=583,no_prior_model_forward=True),f)
        jid=subprocess.check_output(['sbatch','--parsable','--account=p201484','--output='+str(ORIGINAL/'schema-continuation-%j.out'),'cluster/temporal_anchor_audit_r3.sbatch',expected],cwd=ROOT,text=True).strip().split(';')[0];assert jid.isdigit()
        record=dict(status='CPU_SCHEMA_CONTINUATION_SUBMITTED',job_id=jid,original_job_id='1926878',plan_sha256=expected,run_root=str(ORIGINAL),continuation_root=str(ORIGINAL/'schema-continuation-r1'),remaining_seconds=583,repair_sha256=digest(REPORT/'technical-schema-repair-20261109.json'),training=False,new_gpu_jobs=False)
        frozen.write_original(REPORT/'ACTIVE_EXECUTION.json',record);print(json.dumps(record,indent=2),flush=True);return
    assert command=='run';frozen.RUN=ORIGINAL/'schema-continuation-r1';frozen.RUN.mkdir(exist_ok=False)
    def reuse_clocks(p,selection):
        base=Path(p['source_manifest']).parent
        for row in clock['records']:assert digest(base/row['inputs'][0]['path'])==row['source_parquet_sha256']
        frozen.write_original(frozen.RUN/'clocks.json',clock);return clock
    frozen.clock_audit=reuse_clocks
    return frozen.run(expected)
if __name__=='__main__':main(*sys.argv[1:])
