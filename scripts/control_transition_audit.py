"""Freeze/run D11 geometry audit on existing TRAIN files; no fitted models."""
from pathlib import Path
from collections import Counter
import argparse,hashlib,json,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
REPORT=ROOT/'reports/GNN/KONTROLLWECHSEL_2026-11-12'
PLAN=REPORT/'plan-20261112.json'
RUN_POSIX='/data/fs201484/tg12829/sngar-runs/d11-control-audit-20261112-r1'
RUN=Path(RUN_POSIX)
SELECTION=Path('reports/GNN/ZEITANKER_2026-11-09/selection.json')
SOURCE_SHA='21f4696bf1d0ccc94457c2559de83befe2261b12fb8113fd690217f7f7c661ea'
COLUMNS=['videoTimeMs','frameNum','period','balls','homePlayers','awayPlayers']
SOURCE_NAMES=['gar_models/control_transition.py','scripts/control_transition_audit.py','scripts/check_control_transition_audit.py','scripts/report_control_transition_audit.py','tests/test_control_transition.py','reports/GNN/KONTROLLWECHSEL_2026-11-12/PROTOKOLL.md']
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):Path(p).write_text(json.dumps(d,separators=(',',':'),allow_nan=False),encoding='utf-8')

def freeze():
    assert not PLAN.exists()
    old=read(ROOT/'reports/GNN/ZEITANKER_2026-11-09/plan-20261109.json')
    assert sha(ROOT/SELECTION)==old['selection_sha256']=='c560d3c10bcec4c662df579764d7710e494742ae9cad5aa522f43c4de1e2ddbd'
    source=ROOT/'runs/g04-results-20261031/source-train.json';assert sha(source)==SOURCE_SHA
    selected=read(ROOT/SELECTION);assert len(selected['primary'])==847 and len(selected['technical'])==3
    assert len({r['id'] for r in selected['primary']+selected['technical']})==850
    assert Counter(r['label'] for r in selected['primary'])['PASS']==Counter(r['label'] for r in selected['primary'])["PLAYER SUCCESSFUL TACKLE"]==90
    clocks=ROOT/'runs/d10-anchor-evidence-20261109/run/clocks.json';assert sha(clocks)=='811b4a620917ca5ab64bbf1ca244c29998b80138aec7cc74196056bc466f691a'
    predictions=ROOT/'runs/g09-results-20261110/pooled-decisions.json'
    summary=read(ROOT/'runs/g09-results-20261110/summary.json');assert sha(predictions)==summary['pooled_decisions_sha256']
    g09=read(ROOT/'reports/GNN/G09/plan-20261110.json')
    archive=REPORT/'source-20261112.zip';assert not archive.exists()
    sources={n:sha(ROOT/n) for n in SOURCE_NAMES}
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for n in SOURCE_NAMES:z.write(ROOT/n,n)
    p=dict(experiment='D11-control-transition-audit',authorization='User20261112 weiter gehts: continue proposed read-only control-transition diagnosis',
      selection_path=SELECTION.as_posix(),selection_sha256=sha(ROOT/SELECTION),primary=847,technical=3,games=45,classes=old['classes'],
      source_manifest=old['source_manifest'],source_manifest_sha256=SOURCE_SHA,columns=COLUMNS,
      prior_clocks='/data/fs201484/tg12829/sngar-runs/d10-anchor-audit-20261109-r1/clocks.json',prior_clocks_sha256=sha(clocks),
      prior_predictions=g09['run_root']+'/pooled-decisions.json',prior_predictions_sha256=sha(predictions),
      radius_metres=2.,anchor_frame_1based=9,anchor_intervals_1based=[[8,9],[9,10]],source_hashes=sources,source_archive_sha256=sha(archive),run_root=RUN_POSIX,
      clock_tolerance_ms=10.,numeric_check_tolerance_m=1e-9,max_native_cpu_seconds=600,parallel_workers=1,training=False,model_inference=False,gpu_jobs=False,new_videos=False,official_validation_used=False,official_test_used=False,
      limitation='Known game/class-stratified TRAIN diagnosis, not population prevalence, possession ground truth, a classifier performance estimate or causal explanation.')
    write(PLAN,p);print(json.dumps(dict(plan=str(PLAN),sha256=sha(PLAN),sources=len(sources),source_archive_sha256=sha(archive)),indent=2))

def validate(expected):
    assert sha(PLAN)==expected;p=read(PLAN)
    assert p['primary']==847 and p['technical']==3 and p['radius_metres']==2. and not p['training'] and not p['model_inference']
    assert p['run_root']==RUN_POSIX
    for n,h in p['source_hashes'].items():assert sha(ROOT/n)==h,n
    assert sha(REPORT/'source-20261112.zip')==p['source_archive_sha256']
    assert sha(ROOT/p['selection_path'])==p['selection_sha256']
    return p

def run(expected):
    import pyarrow.parquet as pq
    from gar_models.control_transition import clip_summary,grouped_counts
    start=time.monotonic();p=validate(expected)
    assert sha(Path(p['source_manifest']))==p['source_manifest_sha256']
    assert sha(Path(p['prior_clocks']))==p['prior_clocks_sha256'] and sha(Path(p['prior_predictions']))==p['prior_predictions_sha256']
    doc=read(p['source_manifest']);assert doc['hf_split']=='train';index={r['id']:r for r in doc['data']};assert len(index)==len(doc['data'])==62159
    clocks={r['id']:r for r in read(p['prior_clocks'])['records']};selection=read(ROOT/p['selection_path'])
    prior=read(p['prior_predictions']);predictions={v:{r['id']:r['labels']['action']['label'] for r in prior[v]['data']} for v in ['original','duel','G04','mixture']}
    chosen=[(scope,r) for scope in ['primary','technical'] for r in selection[scope]]
    assert not RUN.exists();RUN.mkdir(parents=True,exist_ok=False);write(RUN/'start-claim.json',dict(plan_sha256=expected,training=False,model_inference=False))
    records=[];files={};selected_rows=[];selected_predictions=[]
    for scope,sel in chosen:
        sid=sel['id'];row=index[sid]
        assert row['metadata']['game_id']==int(sel['game_id']) or str(row['metadata']['game_id'])==sel['game_id']
        assert row['labels']['action']['label']==sel['label'] and row['inputs']==sel['inputs']
        media=(Path(p['source_manifest']).parent/row['inputs'][0]['path']).resolve()
        assert media.is_relative_to(Path(p['source_manifest']).parent.resolve()) and media.suffix=='.parquet'
        assert sha(media)==clocks[sid]['source_parquet_sha256'] and clocks[sid]['source_matches_original_G04_byte_audit']
        raw=pq.ParquetFile(media).read(columns=COLUMNS,use_threads=False).to_pylist();summary=clip_summary(raw)
        assert [r['time_ms'] for r in summary['frames']]==clocks[sid]['times_ms']
        assert [r['frame_num'] for r in summary['frames']]==clocks[sid]['frame_numbers']
        offset=summary['frames'][8]['time_ms']-row['metadata']['position_ms'];assert abs(offset)<=10
        records.append(dict(id=sid,scope=scope,game_id=sel['game_id'],label=sel['label'],fold=sel['fold'],anchor_offset_ms=offset,parquet_sha256=sha(media),**summary))
        files[f'parquets/{sid}.parquet']=media;selected_rows.append(row)
        selected_predictions.append(dict(id=sid,predictions={v:z[sid] for v,z in predictions.items()}))
        assert time.monotonic()-start<=p['max_native_cpu_seconds'],'Stop rather than select a partial cohort'
    write(RUN/'audit.json',dict(complete=True,plan_sha256=expected,records=records,grouped_counts=grouped_counts(records),primary=847,technical=3,training=False,model_inference=False))
    write(RUN/'selected-source-rows.json',dict(source_manifest_sha256=SOURCE_SHA,data=selected_rows))
    write(RUN/'selected-predictions.json',dict(source_sha256=p['prior_predictions_sha256'],data=selected_predictions))
    files.update({'plan.json':PLAN,'source.zip':REPORT/'source-20261112.zip','selection.json':ROOT/p['selection_path'],'audit.json':RUN/'audit.json','selected-source-rows.json':RUN/'selected-source-rows.json','selected-predictions.json':RUN/'selected-predictions.json'})
    manifest=RUN/'export-manifest.json';write(manifest,dict(plan_sha256=expected,files={n:dict(sha256=sha(f),bytes=f.stat().st_size) for n,f in files.items()}))
    archive=RUN/'evidence.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for name,path in sorted(files.items()):z.write(path,name)
        z.write(manifest,'export-manifest.json')
    receipt=dict(complete=True,archive=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,files=len(files),native_cpu_seconds=time.monotonic()-start,training=False,model_inference=False,new_gpu_jobs=False,new_videos=False,official_validation_used=False,official_test_used=False)
    assert receipt['native_cpu_seconds']<=600
    write(RUN/'receipt.json',receipt);print(json.dumps(receipt,indent=2),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('command',choices=['freeze','run']);a.add_argument('expected_sha256',nargs='?');args=a.parse_args()
    if args.command=='freeze':freeze()
    else:run(args.expected_sha256)
