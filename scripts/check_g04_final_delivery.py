"""Independent offline audit of saved final G04 evidence, never model inference."""
from pathlib import Path
from copy import deepcopy
import ast,hashlib,json,sys,zipfile
import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'runs/g04-final-evidence-20261103'
R=E/'run';REPORT=ROOT/'reports/DELIVERY/G04'
PLAN_SHA='f2ca780774273df1b530e847c9b369f840dc349de3c267170757229534f30f49'
ARCHIVE_SHA='51f60963dddec9bd375fe64c4ffb92890cb5248900cde72eedf0237f528dfc18'
CLASSES=sorted(['PASS','HEADER','HIGH PASS','OUT','CROSS','THROW IN','SHOT','PLAYER SUCCESSFUL TACKLE','FREE KICK','GOAL'])
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def index(doc):
    rows=doc['data'];ids=[r['id'] for r in rows]
    assert len(ids)==len(set(ids)) and all(isinstance(s,str) and s for s in ids)
    return dict(zip(ids,rows,strict=True))
def labels(doc,ids):
    rows=index(doc);assert set(rows)==set(ids)
    return np.array([CLASSES.index(rows[s]['labels']['action']['label']) for s in ids])
def stats(truth,predicted):
    c=np.bincount(10*truth+predicted,minlength=100).reshape(10,10)
    support=c.sum(1);count=c.sum(0);correct=c.diagonal();assert (support>0).all()
    recall=correct/support
    precision=np.divide(correct,count,out=np.zeros(10,dtype=float),where=count>0)
    f1=2*correct/(support+count)
    return dict(samples=int(c.sum()),classes=CLASSES,balanced_accuracy=float(recall.mean()),accuracy=float(correct.sum()/c.sum()),macro_f1=float(f1.mean()),confusion_matrix=c.tolist(),per_class=[dict(label=cls,support=int(support[i]),correct=int(correct[i]),predicted=int(count[i]),recall=float(recall[i]),precision=float(precision[i]),f1=float(f1[i])) for i,cls in enumerate(CLASSES)])
def vector_check(path,n):
    with np.load(path,allow_pickle=False) as a:out={k:a[k].copy() for k in a.files}
    assert set(out)=={'ids','classes','SUM','MEAN','mixture'}
    assert out['classes'].tolist()==CLASSES and len(out['ids'])==len(set(out['ids'].tolist()))==n
    for name in ['SUM','MEAN','mixture']:
        v=out[name];assert v.shape==(n,10) and np.isfinite(v).all() and (v>=0).all() and (v<=1).all()
        assert np.abs(v.sum(1)-1).max()<=1e-5
    assert out['SUM'].dtype==out['MEAN'].dtype==np.float32 and out['mixture'].dtype==np.float64
    exact=(out['SUM'].astype(np.float64)+out['MEAN'].astype(np.float64))*.5
    assert np.array_equal(out['mixture'],exact)
    return out
def native_guess(values,native):
    priority=np.array([CLASSES.index(c) for c in native])
    return priority[values[:,priority].argmax(1)]
def replay(doc,ids,values,native):
    rows=index(doc);assert set(rows)==set(ids)
    pred=native_guess(values,native)
    mismatch=sum(rows[s]['labels']['action']['label']!=CLASSES[int(pred[i])] for i,s in enumerate(ids))
    delta=max(abs(float(values[i,pred[i]])-float(rows[s]['labels']['action']['confidence'])) for i,s in enumerate(ids))
    assert mismatch==0 and delta<=1e-6
    return dict(ids=len(ids),label_mismatches=mismatch,max_confidence_difference=delta,passed=True)
def model_check(pair,result):
    sys.path.insert(0,str(ROOT/'scripts'))
    from diagnose_known_graph_layers import exact_classes,assemble
    from gar_models.aggregation import configure_aggregation
    import torch
    scope,_,ast_hashes=exact_classes();torch.set_num_threads(1)
    states={};checks={}
    for mode,path in [('SUM',E/'original-sum/best_epoch_65.pt'),('MEAN',R/'full/validated-mean-epoch-37.pt')]:
        state=torch.load(path,map_location='cpu',weights_only=True);states[mode]=state
        assert state['epoch']==pair[mode]['epoch'] and state['monitor']=='balanced_accuracy' and state['mode']=='max'
        assert sha(path)==pair[mode]['checkpoint_sha256']
        assert all(torch.isfinite(t).all() for t in state['state_dict'].values())
        model=configure_aggregation(assemble(scope,state),pair[mode]['aggregation'])
        assert sum(p.numel() for p in model.parameters())==180510 and len(list(model.parameters()))==227
        assert len(model.state_dict())==347 and len(model.backbone.gcn_layers)==20
        for layer in model.backbone.gcn_layers:
            assert layer.conv.aggr==('add' if mode=='SUM' else 'mean')
            assert type(layer.conv.aggr_module).__name__==('SumAggregation' if mode=='SUM' else 'MeanAggregation')
        checks[mode]=dict(strict_pinned_TrackingModel_load=True,aggregation=pair[mode]['aggregation'],layers=20,parameters=180510,parameter_tensors=227,state_keys=347,epoch=int(state['epoch']),checkpoint_sha256=sha(path))
    mean=states['MEAN'];meta=mean['gar_model']
    assert meta['aggregation']=='mean' and meta['variant']=='original' and meta['classes']==pair['MEAN']['classes'] and meta['seed']==42
    assert meta['initial_state_sha256']==result['initial_state_sha256']=='9a795b8b16525e8b73862e1161f6204ca7fd66d130e99b00ac690e2d81d96d00'
    assert meta['plan_sha256']==PLAN_SHA and meta['factory']=='gar_models.aggregation.build_model'
    rawpath=R/'full'/Path(result['native_checkpoint']).relative_to(Path(result['checkpoint']).parent)
    raw=torch.load(rawpath,map_location='cpu',weights_only=True)
    assert sha(rawpath)==result['native_checkpoint_sha256'] and raw['epoch']==mean['epoch']
    assert raw['monitor']==mean['monitor'] and raw['mode']==mean['mode'] and abs(float(raw['best_metric'])-float(mean['best_metric']))<=1e-12
    configure_aggregation(assemble(scope,raw),'mean')
    different=[k for k,t in raw['state_dict'].items() if not torch.equal(t,mean['state_dict'][k])]
    return states,dict(models=checks,native_raw_strict_load=True,native_raw_snapshot_differing_tensors=len(different),raw_snapshot_difference_expected_under_native_lr_rollback=True,pinned_class_ast_hashes=ast_hashes,local_torch_version=str(torch.__version__),scope='Strict architecture/state validation only; no new inference or numeric replay in local Torch version')

def main():
    assert sha(E.with_suffix('.zip'))==ARCHIVE_SHA
    inventory=read(E/'evidence-manifest.json')
    for n,spec in inventory.items():assert sha(E/n)==spec['sha256'] and (E/n).stat().st_size==spec['bytes'],n
    p=read(E/'reports/plan-20261103.json');assert sha(E/'reports/plan-20261103.json')==sha(REPORT/'plan-20261103.json')==PLAN_SHA
    assert p['seed']==42 and p['training_jobs']==1 and p['weights']==[.5,.5]
    archive=E/'reports/source-20261103.zip';assert sha(archive)==p['source_archive_sha256']=='221763abdfa41f9351de82d580f42dd5a01598bfc42fc2a5d9130e249e9ae965'
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist())==len(set(z.namelist()))==len(p['sources'])==56
        assert set(z.namelist())==set(p['sources'])
        for name,h in p['sources'].items():
            assert hashlib.sha256(z.read(name)).hexdigest()==sha(E/'sources'/name)==sha(ROOT/name)==h,name
    technical=read(E/'reports/technical-probe-launch-20261103.json')
    for name,h in technical['sources'].items():assert sha(E/'technical-sources'/name)==sha(ROOT/name)==h
    metadata=read(E/'reports/technical-metadata-resume-20261103.json')
    assert sha(E/'technical-sources/scripts/resume_g04_final_metadata.py')==metadata['launcher_sha256']
    assert sha(E/'original-sum/candidate-freeze.json')==metadata['restored_metadata_sha256']
    assert sha(E/'original-sum/manifest-audit.json')==metadata['original_manifest_audit_sha256']
    fn=next(n for n in ast.parse((E/'sources/scripts/final_g04.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='freeze')
    start=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='frozen')
    # Python3.13 omits empty AST fields by default; retain the original3.12 dump.
    options=dict(show_empty=True) if sys.version_info>=(3,13) else {}
    assert hashlib.sha256(ast.dump(ast.Module(body=fn.body[start:],type_ignores=[]),include_attributes=False,**options).encode()).hexdigest()==metadata['executed_tail_ast_sha256']
    manifests={};audits={};old_audit=read(E/'original-sum/manifest-audit.json')
    for role in ['train','valid']:
        path=E/f'manifests/{role}.json';assert sha(path)==p[role]['sha256']==old_audit[role]['sha256']
        doc=read(path);rows=index(doc);games=sorted({str(r['metadata']['game_id']) for r in rows.values()})
        counts={c:sum(r['labels']['action']['label']==c for r in rows.values()) for c in CLASSES}
        assert len(rows)==p[role]['count'] and games==p[role]['game_ids'] and counts==p[role]['class_counts']
        assert all(counts.values());manifests[role]=rows;audits[role]=dict(samples=len(rows),games=len(games),class_counts=counts)
    assert audits['train']['samples']==62159 and audits['train']['games']==45 and audits['valid']['samples']==12091 and audits['valid']['games']==9
    assert not (manifests['train'].keys() & manifests['valid'].keys())
    assert not (set(p['train']['game_ids']) & set(p['valid']['game_ids']))
    cfg=yaml.safe_load((R/'full/config.yaml').read_text());base=yaml.safe_load((E/'original-sum/config.yaml').read_text())
    assert sha(E/'original-sum/config.yaml')=='0e4d9234512e852e04971f69cb350c043eebd53b38e314ac3c1ecafc0d3fccd4'
    expected=deepcopy(base);expected['SYSTEM']['paths']=deepcopy(cfg['SYSTEM']['paths']);expected['DATA']['common']['splits']['test']=deepcopy(base['DATA']['common']['splits']['valid'])
    assert cfg==expected and sha(R/'full/config.yaml')==read(R/'full/manifest-audit.json')['config_sha256']
    result=read(R/'full/result.json');pair=read(R/'pair-freeze.json');done=read(R/'submission-check.json')
    assert result['complete'] and result['seed']==42 and not result['probe'] and result['parameters']==180510
    assert result['plan_sha256']==pair['original_plan_sha256']==PLAN_SHA and pair['weights']==[.5,.5] and pair['classes']==CLASSES
    assert pair['test_inputs_read'] is pair['test_labels_read'] is False
    assert sha(R/'pair-freeze.json')==result['pair_freeze_sha256']==done['pair_freeze_sha256']
    states,model_audit=model_check(pair,result)
    a=vector_check(R/'full/validation-vectors.npz',12091);ids=a['ids'].tolist();truth=labels(read(E/'manifests/valid.json'),ids)
    assert set(ids)==set(manifests['valid']) and sha(R/'full/validation-vectors.npz')==result['validation_vectors_sha256']
    history_path=R/'full'/Path(result['historical_predictions']).relative_to(Path(result['checkpoint']).parent)
    assert sha(history_path)==result['historical_sha256']
    replays=dict(MEAN=replay(read(history_path),ids,a['MEAN'],pair['MEAN']['classes']),SUM=replay(read(E/'original-sum/predictions_valid_epoch_65.json'),ids,a['SUM'],pair['SUM']['classes']))
    assert sha(E/'original-sum/predictions_valid_epoch_65.json')==p['artifacts'][p['sum_history']]
    assert replays['MEAN']['max_confidence_difference']==result['replay']['max_confidence_difference']
    assert replays['SUM']['max_confidence_difference']==result['sum_replay']['max_confidence_difference']
    assert replay(read(R/'full/validation-replay.json'),ids,a['MEAN'],pair['MEAN']['classes'])['max_confidence_difference']==0
    metrics={mode:stats(truth,native_guess(a[mode],pair[mode]['classes']) if mode!='mixture' else a[mode].argmax(1)) for mode in ['SUM','MEAN','mixture']}
    native_metrics=read(R/'full/validation-metrics.json');assert native_metrics['known_selection_validation'] and not native_metrics['fresh_holdout']
    for mode,m in metrics.items():
        old=native_metrics['metrics'][mode]
        assert m['per_class']==old['per_class'] and m['confusion_matrix']==old['confusion_matrix']
        for key in ['balanced_accuracy','accuracy','macro_f1']:assert abs(m[key]-old[key])<=1e-15
    selection=read(R/'full/native-selection-proof.json');assert selection['native_epoch']==37 and selection['observed_epochs']==selection['last_observed_epoch']==79
    all_epochs=[]
    for epoch in range(1,80):
        h=read(history_path.parent.parent/str(epoch)/f'predictions_valid_epoch_{epoch}.json')
        ba=stats(truth,labels(h,ids))['balanced_accuracy'];all_epochs.append(dict(epoch=epoch,balanced_accuracy=ba))
    best=max(all_epochs[:-1],key=lambda r:r['balanced_accuracy'])
    assert best['epoch']==37 and abs(best['balanced_accuracy']-float(states['MEAN']['best_metric']))<=1e-12
    log=(R/'full-1906058.out').read_text(encoding='utf-8')
    assert 'Early stopping at epoch 79' in log and result['native_checkpoint'] in log
    stage=read(E/'blind-stage-proofs/stage-complete.json')
    for name,h in stage['files_sha256'].items():assert sha(E/'blind-stage-proofs'/name)==h
    expected_ids=read(E/'blind-stage-proofs/expected-ids.json');inputs=index(read(E/'blind-stage-proofs/inputs.json'))
    assert len(expected_ids)==len(set(expected_ids))==len(inputs)==13689 and set(inputs)==set(expected_ids)
    assert all(set(row)=={'id','inputs'} for row in inputs.values())
    assert not stage['ground_truth_columns_decoded'] and not stage['source_json_sidecars_read']
    infer=read(R/'inference-plan.json');started=read(R/'inference-started.json')
    assert infer['pair_freeze_sha256']==sha(R/'pair-freeze.json') and sha(R/'inference-plan.json')==done['inference_plan_sha256']==started['inference_plan_sha256']
    assert infer['original_plan_sha256']==PLAN_SHA and infer['classes']==CLASSES and infer['execution']==p['inference']
    assert infer['stage_sha256']==sha(E/'blind-stage-proofs/stage-complete.json')
    assert started['test_inputs_read_after_pair_freeze'] and not started['test_ground_truth_read'] and not started['training']
    assert started['projected_tracking_columns']==['videoTimeMs','frameNum','period','balls','homePlayers','awayPlayers']
    infercfg=yaml.safe_load((R/'inference/inference.yaml').read_text())
    for key in ['MODEL','TRAIN']:assert infercfg[key]==base[key]
    assert infercfg['DATA']['inputs']==base['DATA']['inputs'] and infercfg['SYSTEM']['device']=='cpu'
    t=vector_check(R/'inference/probabilities.npz',13689);tids=t['ids'].tolist();assert set(tids)==set(expected_ids)
    assert sha(R/'inference/probabilities.npz')==done['probabilities_sha256']
    with zipfile.ZipFile(E/'original-sum/previous-prediction-only.zip') as z:
        assert z.namelist()==['predictions.json'];previous=read_json_bytes(z.read('predictions.json'))
    technical_test_replay=replay(previous,tids,t['SUM'],pair['SUM']['classes']);assert technical_test_replay['max_confidence_difference']==0
    archive=R/Path(done['archive']).name;assert sha(archive)==done['zip_sha256'] and archive.stat().st_size==done['zip_bytes']
    with zipfile.ZipFile(archive) as z:
        assert z.namelist()==['predictions.json'];raw=z.read('predictions.json');assert hashlib.sha256(raw).hexdigest()==done['predictions_sha256'];doc=read_json_bytes(raw)
    assert doc['version']=='2.0' and doc['task']=='action_classification' and doc['metadata']['type']=='predictions'
    rows=index(doc);assert set(rows)==set(expected_ids);pred=t['mixture'].argmax(1);confidence=t['mixture'].max(1)
    for i,s in enumerate(tids):
        action=rows[s]['labels']['action'];assert action['label']==CLASSES[int(pred[i])] and action['confidence']==float(confidence[i])
    assert not done['uploaded'] and not done['test_ground_truth_read'] and not done['local_test_scoring_performed']
    accounting=(E/'job-accounting.txt').read_text();assert '1906058|COMPLETED|0:0|01:11:06|' in accounting and '1906059|COMPLETED|0:0|00:01:51|' in accounting
    output=dict(passed=True,evidence_archive_sha256=ARCHIVE_SHA,evidence_files_verified=len(inventory),frozen_sources_verified=56,additional_probe_sources_verified=3,metadata_repair_proofs_verified=True,plan_sha256=PLAN_SHA,models=model_audit,data=audits,ids_and_games_disjoint=True,original_recipe_unchanged=True,initial_state_sha256=result['initial_state_sha256'],native_selection=selection,all_observed_epochs=all_epochs,valid_replays=replays,known_selection_validation_metrics=metrics,fresh_holdout=False,valid_mixture_minus_sum_pp=100*(metrics['mixture']['balanced_accuracy']-metrics['SUM']['balanced_accuracy']),test=dict(technical_checks_only=True,samples=13689,unique_expected_ids=True,all_component_vectors_finite=True,exact_float64_50_50=True,canonical_alphabetical_ties=True,sole_zip_member='predictions.json',unchanged_sum_prediction_only_self_replay=technical_test_replay,ground_truth_read=False,local_scoring=False),submission=dict(path=str(archive.resolve()),zip_sha256=done['zip_sha256'],bytes=done['zip_bytes'],uploaded=False),jobs=dict(training='1906058',finish='1906059',training_slurm_seconds=4266,probe_seconds=59,total_gpu_hours=(4266+59)/3600,cpu_finish_seconds=111))
    target=REPORT/'independent-delivery-check-20261103.json';assert not target.exists();target.write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(dict(passed=True,report=str(target),epoch=37,BA={k:v['balanced_accuracy'] for k,v in metrics.items()},VALID_mixture_minus_SUM_pp=output['valid_mixture_minus_sum_pp'],test_samples=13689,submission=str(archive)),indent=2))
def read_json_bytes(b):return json.loads(b)
if __name__=='__main__':main()
