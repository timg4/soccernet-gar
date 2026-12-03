"""Secure completed Q03 artifacts and predeclared native diagnostic clips."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import tarfile

from prepare_ball_quality_run import read_plan
from summarize_ball_quality import checked_result
from analyze_tracking_run import index_rows
from prepare_tracking_run import sha256


def native_frames(path):
    import pyarrow.parquet as pq
    frames=[]
    def records(raw):return json.loads(raw) if isinstance(raw,str) else raw or []
    for row in pq.ParquetFile(path).read(columns=['videoTimeMs','frameNum','balls','homePlayers','awayPlayers'],use_threads=False).to_pylist():
        objects=[]
        for key,team in [('balls','ball'),('homePlayers','home'),('awayPlayers','away')]:
            data=records(row[key]);data=data[:1] if team=='ball' else sorted(data,key=lambda p:int(p.get('jerseyNum',0)))[:11]
            for p in data:
                x,y=p.get('x'),p.get('y')
                if x is None or y is None or not all(math.isfinite(float(v)) for v in [x,y]):continue
                jersey=str(p.get('jerseyNum',''))
                obj={'id':'ball' if team=='ball' else f'{team}:{jersey}','team':team,'number':'' if team=='ball' else jersey,
                     'x':float(x),'y':float(y),'visibility':p.get('visibility','UNKNOWN'),'confidence':p.get('confidence')}
                if team=='ball':obj['z']=p.get('z')
                objects.append(obj)
        frames.append({'time_ms':float(row['videoTimeMs']),'frame_num':row['frameNum'],'objects':objects})
    if len(frames)!=16:raise ValueError('Expected exactly sixteen native frames')
    return frames


def export(plan_path,ledger,summary_path,inspection_plan,output):
    if output.exists():raise ValueError('Refusing to overwrite completed export')
    plan,protocol=read_plan(plan_path)
    if sha256(plan_path)!='13baa2465763890b98de143c240d48919977026a84db8d7827f3319e33ed1d3d':raise ValueError('Different Q03 plan')
    summary=json.loads(summary_path.read_text())
    if not summary['complete'] or summary['plan_sha256']!=sha256(plan_path):raise ValueError('Incomplete summary')
    source_path=Path(plan['train_manifest_path']);source=index_rows(json.loads(source_path.read_text()))
    pooled={v:{} for v in ['constant','real']};fold_by_id={};runs=[]
    for line in ledger.read_text().splitlines():
        run=Path(line);audit,result,report,pred,annotations=checked_result(run,plan_path,'q03_full')
        variant=result['variant'];indexed=index_rows(pred)
        if indexed.keys() & pooled[variant].keys():raise ValueError('Duplicate OOF IDs')
        pooled[variant].update(indexed)
        for sid in indexed:fold_by_id[sid]=result['fold']
        runs.append((run,audit,result))
    if len(runs)!=6 or any(p.keys()!=source.keys() for p in pooled.values()):raise ValueError('Incomplete completed OOF export')
    with gzip.open(plan['quality_file'],'rt') as f:quality={r['id']:r for r in (json.loads(line) for line in f)}
    fixed=json.loads(inspection_plan.read_text());labels=set(fixed['labels'])
    def correct(sid,v):return pooled[v][sid]['labels']['action']['label']==source[sid]['labels']['action']['label']
    def eligible(sid):
        q=quality[sid];return q['ball_missing']==q['ball_unknown']==0 and q['ball_estimated']>=8
    categories={
        'gain':lambda sid:eligible(sid) and not correct(sid,'constant') and correct(sid,'real'),
        'harm':lambda sid:eligible(sid) and correct(sid,'constant') and not correct(sid,'real'),
        'control':lambda sid:quality[sid]['ball_visible']==16 and correct(sid,'constant') and correct(sid,'real')}
    clips=[];selection=[]
    for category,rule in categories.items():
        candidates=[sid for sid,row in source.items() if row['labels']['action']['label'] in labels and rule(sid)]
        candidates.sort(key=lambda sid:hashlib.sha256(('20261030'+sid).encode('utf-8')).hexdigest())
        selection.append({'category':category,'candidate_count':len(candidates),'selected':candidates[0] if candidates else None})
        if not candidates:continue
        sid=candidates[0];row=source[sid]
        inputs=[i for i in row['inputs'] if i['type']=='tracking_parquet']
        if len(inputs)!=1:raise ValueError('Expected one raw tracking input')
        path=(source_path.parent/inputs[0]['path']).resolve()
        if not path.is_relative_to(source_path.parent.resolve()):raise ValueError('Media leaves official train')
        frames=native_frames(path)
        trace=''.join(next(({'VISIBLE':'V','ESTIMATED':'E'}.get(o['visibility'],'U') for o in frame['objects'] if o['team']=='ball'),'M') for frame in frames)
        if trace!=quality[sid]['ball_trace']:raise ValueError('Native clip quality mismatch')
        clips.append({'id':sid,'title':f'Fall {chr(65+len(clips))}','category':category,
                      'game_id':str(row['metadata']['game_id']),'fold':fold_by_id[sid],
                      'truth':row['labels']['action']['label'],'predictions':{v:pooled[v][sid]['labels']['action'] for v in pooled},
                      'frames':frames,'quality':quality[sid],'input_file':inputs[0]['path'],'media_sha256':sha256(path)})
    output.mkdir(parents=True)
    bundle={'version':3,'purpose':'predeclared qualitative diagnosis; not a representative performance sample',
            'source_split':'official train only','source_manifest_sha256':plan['train_manifest_sha256'],
            'plan_sha256':sha256(plan_path),'inspection_plan_sha256':sha256(inspection_plan),'selection':selection,
            'tracking':'Native coordinates and sixteen timestamps, source visibility/confidence retained; no smoothing or interpolation.',
            'prediction_scope':'OOF; each predicting model excluded the clip game from training and checkpoint selection',
            'official_validation_used':False,'official_test_used':False,'clips':clips}
    (output/'inspection-clips.json').write_text(json.dumps(bundle,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    files={}
    archive=output/'q03-native-results.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for path,name in [(summary_path,'summary.json'),(plan_path,'plan.json'),(inspection_plan,'inspection-plan.json'),(output/'inspection-clips.json','inspection-clips.json')]:
            tar.add(path,arcname=name);files[name]=sha256(path)
        for run,audit,result in runs:
            prefix=f"fold-{result['fold']}-{result['variant']}"
            for relative in ['manifest-audit.json','config.yaml','training-started.json','result.json',
                             'validation-replay/replay-check.json','assessment/report.json','assessment/frozen-checkpoint.json','assessment/predictions.json']:
                path=run/relative;name=prefix+'/'+relative;tar.add(path,arcname=name);files[name]=sha256(path)
            checkpoint=Path(result['checkpoint']);name=prefix+'/selected-checkpoint.pt'
            tar.add(checkpoint,arcname=name);files[name]=sha256(checkpoint)
    manifest={'complete':True,'archive_sha256':sha256(archive),'archive_bytes':archive.stat().st_size,
              'files':files,'selection':selection,'no_additional_training':True,'official_validation_used':False,'official_test_used':False}
    (output/'export-manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({'archive_bytes':manifest['archive_bytes'],'archive_sha256':manifest['archive_sha256'],'selection':selection},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['plan','ledger','summary','inspection-plan','output-dir']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();export(a.plan.resolve(),a.ledger.resolve(),a.summary.resolve(),a.inspection_plan.resolve(),a.output_dir.resolve())
