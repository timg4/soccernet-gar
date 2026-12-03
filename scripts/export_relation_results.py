"""Archive complete R01 results and choose the predeclared TRAIN diagnosis cases."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from prepare_relation_run import read_plan
from prepare_tracking_run import sha256
from summarize_relations import checked_result
from analyze_tracking_run import index_rows
from export_ball_quality_results import native_frames

PLAN_SHA='c7780151a31a5833fdaa753df652b8d76cfd05b21dc504806b2dd82350fdb836'


def main():
    import torch
    from opensportslib.apis import ClassificationModel
    from opensportslib.models.base.tracking import TrackingModel
    from gar_models.relations import TrackingWithRelations
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['plan','ledger','summary','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if sha256(a.plan)!=PLAN_SHA:raise ValueError('Different frozen R01 plan')
    plan,protocol=read_plan(a.plan)
    if sha256(Path(plan['source_archive']))!=plan['source_archive_sha256']:raise ValueError('Source archive changed')
    if a.output.exists():raise ValueError('Never overwrite an inspected export')
    summary=json.loads(a.summary.read_text())
    if not summary['complete'] or summary['plan_sha256']!=PLAN_SHA:raise ValueError('Incomplete/mismatched summary')
    source_path=Path(plan['train_manifest_path']);source=index_rows(json.loads(source_path.read_text()))
    if sha256(source_path)!=plan['train_manifest_sha256']:raise ValueError('Original source changed')
    pooled={'pointwise':{},'temporal':{}};fold_by_id={};runs=[];checkpoint_checks=[]
    torch.set_num_threads(1)
    for line in a.ledger.read_text().splitlines():
        run=Path(line);result,report,pred,ann=checked_result(run,a.plan,'r01_full')
        audit=json.loads((run/'manifest-audit.json').read_text());v=result['variant'];indexed=index_rows(pred)
        if indexed.keys()&pooled[v].keys():raise ValueError('Duplicate OOF IDs')
        pooled[v].update(indexed)
        for sid in indexed:fold_by_id[sid]=result['fold']
        checkpoint=Path(result['checkpoint'])
        if not checkpoint.resolve().is_relative_to(run.resolve()):raise ValueError('Checkpoint leaves run')
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        metadata=state['gar_model']
        if metadata['plan_sha256']!=PLAN_SHA or metadata['variant']!=v or metadata['implementation_sha256']!=plan['implementation_sha256']:
            raise ValueError('Checkpoint model metadata changed')
        if state['monitor']!='balanced_accuracy' or state['mode']!='max':raise ValueError('Changed selection rule')
        config_path=checkpoint.parent/'config.yaml';config=ClassificationModel(config=str(config_path)).config
        model=TrackingWithRelations(TrackingModel(config,torch.device('cpu')),v).eval()
        model.load_state_dict(state['state_dict'],strict=True)
        params=sum(x.numel() for x in model.parameters())
        if params!=plan['parameters'][v] or not all(torch.isfinite(x).all() for x in state['state_dict'].values()):
            raise ValueError('Invalid weights/architecture')
        historical=checkpoint.parent.parent/str(state['epoch'])/f'predictions_valid_epoch_{state["epoch"]}.json'
        if not historical.is_file():raise ValueError('Historical selected-epoch predictions missing')
        checkpoint_checks.append(dict(fold=result['fold'],variant=v,parameters=params,epoch=state['epoch'],
                                     strict_cpu_load_passed=True,weights_only=True,checkpoint_sha256=sha256(checkpoint)))
        runs.append((run,audit,result,checkpoint,historical,config_path))
        del model,state
    if len(runs)!=6 or any(set(v)!=set(source) for v in pooled.values()):raise ValueError('Incomplete six-run OOF coverage')
    # Fixed original quality file is used only for the predeclared diagnostic selection.
    qplan=json.loads((ROOT/'reports/BALLFLAGS/plan-2026-10-26-r2.json').read_text())
    qpath=Path(qplan['quality_file'])
    if sha256(qpath)!=qplan['quality_file_sha256'] or qplan['train_manifest_sha256']!=plan['train_manifest_sha256']:
        raise ValueError('Quality file changed or belongs to a different source')
    with gzip.open(qpath,'rt') as f:quality={r['id']:r for r in map(json.loads,f)}
    labels={'PASS','PLAYER SUCCESSFUL TACKLE'}
    def correct(sid,v):return pooled[v][sid]['labels']['action']['label']==source[sid]['labels']['action']['label']
    rules={'gain':lambda s:not correct(s,'pointwise') and correct(s,'temporal'),
           'harm':lambda s:correct(s,'pointwise') and not correct(s,'temporal'),
           'control':lambda s:correct(s,'pointwise') and correct(s,'temporal') and quality[s]['ball_visible']==16}
    selection=[];clips=[]
    for category,rule in rules.items():
        eligible=[s for s,row in source.items() if row['labels']['action']['label'] in labels and quality[s]['ball_missing']==0 and rule(s)]
        eligible.sort(key=lambda s:hashlib.sha256(('20261101'+s).encode()).hexdigest())
        sid=eligible[0] if eligible else None
        selection.append(dict(category=category,candidate_count=len(eligible),selected=sid))
        if sid is None:continue
        row=source[sid];inputs=[v for v in row['inputs'] if v['type']=='tracking_parquet'];assert len(inputs)==1
        path=(source_path.parent/inputs[0]['path']).resolve()
        if not path.is_relative_to(source_path.parent.resolve()):raise ValueError('Inspection media leaves TRAIN')
        frames=native_frames(path)
        clips.append(dict(id=sid,title=f'Fall {chr(65+len(clips))}',category=category,game_id=str(row['metadata']['game_id']),
                          fold=fold_by_id[sid],truth=row['labels']['action']['label'],
                          predictions={v:pooled[v][sid]['labels']['action'] for v in pooled},
                          frames=frames,quality=quality[sid],input_file=inputs[0]['path'],media_sha256=sha256(path)))
    a.output.mkdir(parents=True)
    inspection=dict(viewer_id='sngar-r01-inspection-20261029',source_split='train',plan_sha256=PLAN_SHA,
                    selection=selection,selection_seed_prefix='20261101',clips=clips,
                    purpose='Predeclared deliberate diagnosis, not a performance sample',
                    interpolation=False,new_videos=False,official_validation_used=False,official_test_used=False)
    (a.output/'inspection-clips.json').write_text(json.dumps(inspection,separators=(',',':')),encoding='utf-8')
    (a.output/'checkpoint-checks.json').write_text(json.dumps(checkpoint_checks,indent=2))
    files={};archive=a.output/'r01-native-results.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        def add(path,name):
            path=Path(path)
            if name in files or not path.is_file():raise ValueError('Missing/duplicate export file')
            tar.add(path,arcname=name,recursive=False);files[name]=sha256(path)
        for path,name in [(a.plan,'plan.json'),(a.summary,'summary.json'),(Path(plan['grouped_protocol_path']),'protocol.json'),
                          (source_path,'source-train.json'),(a.output/'inspection-clips.json','inspection-clips.json'),
                          (a.output/'checkpoint-checks.json','checkpoint-checks.json')]:add(path,name)
        for f in protocol['folds']:
            for role,entry in f['splits'].items():add(entry['path'],f'fold-{f["fold"]}/manifests/{role}.json')
        for run,audit,result,checkpoint,historical,config_path in runs:
            prefix=f'fold-{result["fold"]}-{result["variant"]}'
            for rel in ['manifest-audit.json','config.yaml','training-started.json','result.json',
                        'validation-replay/replay-check.json','validation-replay/predictions.json',
                        'assessment/report.json','assessment/frozen-checkpoint.json','assessment/predictions.json']:
                add(run/rel,prefix+'/'+rel)
            add(checkpoint,prefix+'/selected-checkpoint.pt');add(config_path,prefix+'/checkpoint-config.yaml')
            add(historical,prefix+'/selected-epoch-predictions.json')
        for b in plan['baseline_E01']:
            prefix=f'fold-{b["fold"]}-E01';run=Path(b['run_dir'])
            for rel in ['manifest-audit.json','config.yaml','assessment/report.json','assessment/predictions.json','validation-replay/replay-check.json']:
                add(run/rel,prefix+'/'+rel)
    export=dict(complete=True,archive_sha256=sha256(archive),archive_bytes=archive.stat().st_size,files=files,
                checkpoint_cpu_loads=checkpoint_checks,selection=selection,plan_sha256=PLAN_SHA,
                export_script_sha256=sha256(Path(__file__)),new_training=False,official_validation_used=False,official_test_used=False)
    (a.output/'export-manifest.json').write_text(json.dumps(export,indent=2))
    print(json.dumps({k:export[k] for k in ['archive_sha256','archive_bytes','selection']},indent=2),flush=True)


if __name__=='__main__':main()
