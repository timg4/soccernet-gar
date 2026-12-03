"""Fixed final G04 pair inference after pair freeze, label-blind projected I/O."""
from pathlib import Path
from copy import deepcopy
import json,time,zipfile
import numpy as np
import torch,yaml
from final_g04 import ROOT,REPORT,RUN,PLAN,SUMRUN,SUMSHA,load,read,write,environment
from prepare_tracking_run import sha256
from gar_models.fixed_pair import CLASSES,align,fuse,predictions

def run():
    from opensportslib.apis import ClassificationModel
    from gar_models.aggregation import build_model
    from gar_models.submission_tracking import LabelBlindTrackingDataset
    from gar_models.submission_io import TRACKING_COLUMNS
    from infer_submission_e01 import blind_collate,package
    from gar_models.dispatch_capture import prediction_difference
    from torch.utils.data import DataLoader
    environment();p=load();trained=read(RUN/'full/result.json');pairpath=RUN/'pair-freeze.json';pair=read(pairpath)
    assert trained['complete'] and not trained['probe'] and trained['replay']['passed'] and trained['pair_freeze_sha256']==sha256(pairpath)
    assert pair['original_plan_sha256']==sha256(PLAN) and pair['weights']==[.5,.5] and pair['classes']==list(CLASSES) and pair['SUM']['checkpoint_sha256']==SUMSHA
    for mode in ['SUM','MEAN']:assert sha256(Path(pair[mode]['checkpoint']))==pair[mode]['checkpoint_sha256']
    assert not (RUN/'inference-started.json').exists() and not (RUN/'inference-plan.json').exists()
    # This is the first test-stage access in the final-pair workflow. Both models
    # and the exact semantic fusion have already been frozen, without a score gate.
    stage=Path(p['existing_blind_stage']);proof=read(stage/'stage-complete.json')
    assert proof['complete'] and proof['clips']==13689 and proof['ground_truth_columns_decoded'] is False and proof['source_json_sidecars_read'] is False
    assert proof['metadata_columns_decoded']==['sample_id','sample_index','shard_name']
    for n,h in proof['files_sha256'].items():assert sha256(stage/n)==h
    inputs=read(stage/'inputs.json');assert all(set(r)=={'id','inputs'} for r in inputs['data'])
    expected=read(stage/'expected-ids.json');assert len(expected)==len(set(expected))==13689
    media=read(stage/'media-proof.json');assert len(media)==13689 and {r['id'] for r in media}==set(expected)
    for r in media:
        path=(stage/r['path']).resolve();assert path.is_relative_to(stage.resolve()) and sha256(path)==r['sha256']
    inference=dict(pair_freeze_sha256=sha256(pairpath),original_plan_sha256=sha256(PLAN),stage_sha256=sha256(stage/'stage-complete.json'),component_hashes={k:pair[k]['checkpoint_sha256'] for k in ['SUM','MEAN']},execution=p['inference'],classes=list(CLASSES),fusion='fixed50/50 float64 after semantic alignment; alphabetical ties',training=False,test_ground_truth_read=False)
    write(RUN/'inference-plan.json',inference)
    output=RUN/'inference';output.mkdir(exist_ok=False)
    cfgdoc=yaml.safe_load((SUMRUN/'config.yaml').read_text());old=deepcopy(cfgdoc)
    cfgdoc['SYSTEM']['device']='cpu';cfgdoc['SYSTEM']['gpu']['count']=0
    for k in ['log_dir','save_dir','work_dir']:cfgdoc['SYSTEM']['paths'][k]=str(output/k)
    cfgdoc['DATA']['common']['data_root']=str(stage);cfgdoc['DATA']['common']['classes']=pair['SUM']['classes']
    for role in ['train','valid','test']:cfgdoc['DATA']['common']['splits'][role]['annotation_path']=str(stage/'inputs.json');cfgdoc['DATA']['common']['splits'][role]['source_path']=str(stage)
    assert cfgdoc['MODEL']==old['MODEL'] and cfgdoc['TRAIN']==old['TRAIN'] and cfgdoc['DATA']['inputs']==old['DATA']['inputs']
    configpath=output/'inference.yaml';configpath.write_text(yaml.safe_dump(cfgdoc,sort_keys=False));cfg=ClassificationModel(config=str(configpath)).config
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    ds=LabelBlindTrackingDataset(cfg,str(stage/'inputs.json'),split='test')
    assert len(ds)==13689 and not ds.transforms and [ds.label_map[i] for i in range(10)]==pair['SUM']['classes'] and all(r.get('label') is None for r in ds.samples)
    models={}
    for mode in ['SUM','MEAN']:
        component=pair[mode];state=torch.load(component['checkpoint'],map_location='cpu',weights_only=True)
        assert state['epoch']==component['epoch'] and state['monitor']=='balanced_accuracy' and state['mode']=='max' and all(torch.isfinite(v).all() for v in state['state_dict'].values())
        if mode=='MEAN':assert state['gar_model']['aggregation']=='mean' and state['gar_model']['classes']==component['classes']
        model=build_model(cfg,torch.device('cpu'),component['aggregation']);model.load_state_dict(state['state_dict'],strict=True);model.eval();assert sum(v.numel() for v in model.parameters())==180510
        models[mode]=model
    with (RUN/'inference-started.json').open('x') as f:json.dump(dict(inference_plan_sha256=sha256(RUN/'inference-plan.json'),pair_freeze_sha256=sha256(pairpath),projected_tracking_columns=TRACKING_COLUMNS,test_ground_truth_read=False,test_inputs_read_after_pair_freeze=True,training=False),f,indent=2)
    dl=DataLoader(ds,batch_size=32,num_workers=4,shuffle=False,drop_last=False,collate_fn=blind_collate,persistent_workers=True,prefetch_factor=2,generator=torch.Generator().manual_seed(42))
    ids=[];values={m:[] for m in ['SUM','MEAN']};began=time.monotonic()
    with torch.inference_mode():
        for batch in dl:
            assert 'labels' not in batch;ids.extend(batch['id'])
            for mode in ['SUM','MEAN']:values[mode].append(models[mode](batch).softmax(-1).cpu().numpy())
            if len(ids)%1024==0:print(f'Fixed pair predicted {len(ids)}/13689 unlabeled inputs',flush=True)
    assert len(ids)==len(set(ids))==13689 and set(ids)==set(expected)
    raw={mode:np.concatenate(v) for mode,v in values.items()};mixture=fuse(raw['SUM'],pair['SUM']['classes'],raw['MEAN'],pair['MEAN']['classes'])
    doc=predictions(ids,mixture);document=dict(version='2.0',task='action_classification',dataset_name='soccernet_gar_2027_predictions',metadata=dict(type='predictions'),data=doc['data'])
    # Technical self-replay of the unchanged SUM component against its earlier
    # prediction-only archive; no test truth or performance score is read.
    with zipfile.ZipFile(p['existing_sum_submission']) as z:
        assert z.namelist()==['predictions.json'];historical=json.loads(z.read('predictions.json'))
    native=pair['SUM']['classes'];v=raw['SUM'];sumdoc={'data':[dict(id=sid,labels={'action':dict(label=native[int(i)],confidence=float(c))}) for sid,i,c in zip(ids,v.argmax(1),v.max(1),strict=True)]}
    replay=prediction_difference(historical,sumdoc);write(output/'sum-prediction-replay.json',replay);assert replay['passed']
    np.savez_compressed(output/'probabilities.npz',ids=np.asarray(ids),classes=np.asarray(CLASSES),SUM=align(raw['SUM'],pair['SUM']['classes']),MEAN=align(raw['MEAN'],pair['MEAN']['classes']),mixture=mixture)
    archive=RUN/f'submission-g04-s42-sum65-mean{pair["MEAN"]["epoch"]}.zip';packagecheck=package(document,expected,archive)
    for mode in ['SUM','MEAN']:assert sha256(Path(pair[mode]['checkpoint']))==pair[mode]['checkpoint_sha256']
    result=dict(complete=True,**packagecheck,archive=str(archive),pair_freeze_sha256=sha256(pairpath),inference_plan_sha256=sha256(RUN/'inference-plan.json'),probabilities_sha256=sha256(output/'probabilities.npz'),mean_checkpoint_sha256=pair['MEAN']['checkpoint_sha256'],sum_checkpoint_sha256=SUMSHA,sum_component_self_replay=replay,elapsed_seconds=time.monotonic()-began,test_ground_truth_read=False,local_test_scoring_performed=False,new_training=False,uploaded=False)
    write(RUN/'submission-check.json',result);write(REPORT/'ACTIVE_EXECUTION.json',dict(status='SUBMISSION_READY_PENDING_INDEPENDENT_CHECK',run_root=str(RUN),archive=str(archive),plan_sha256=sha256(PLAN)))
    print(json.dumps(result,indent=2),flush=True)
