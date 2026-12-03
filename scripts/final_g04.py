"""One fixed G04 final MEAN partner, then frozen50/50 submission preparation."""
from pathlib import Path
from copy import deepcopy
import argparse,json,sys,subprocess,zipfile,gc,time,os
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from prepare_tracking_run import sha256,read_manifest
REPORT=ROOT/'reports/DELIVERY/G04'
RUN=Path('/data/fs201484/tg12829/sngar-runs/g04-final-mean-20261103-r1')
PLAN=REPORT/'plan-20261103.json'
SUMRUN=Path('/data/fs201484/tg12829/sngar-runs/E01-s42-wZxQCGEc')
SUM=SUMRUN/'checkpoints/graph_conv/63de5933/best/best_epoch_65.pt'
SUMSHA='24b2750803b49abe264a562661021bd168c5e2b261af1b48c7a80eb067aa3cc0'
SUMCFG='0e4d9234512e852e04971f69cb350c043eebd53b38e314ac3c1ecafc0d3fccd4'
REV='b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68'
OSL=Path('/data/fs201484/tg12829/software/opensportslib-gar')

def read(p):return json.loads(Path(p).read_text())
def write(p,d):Path(p).write_text(json.dumps(d,indent=2))
def environment(gpu=False):
    import torch,torch_geometric,opensportslib
    assert str(torch.__version__)=='2.12.1+cu130' and torch_geometric.__version__=='2.8.1'
    assert subprocess.check_output(['git','-C',str(OSL),'rev-parse','HEAD'],text=True).strip()==REV
    assert not subprocess.check_output(['git','-C',str(OSL),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assert Path(opensportslib.__file__).resolve().is_relative_to(OSL)
    if gpu:assert torch.cuda.is_available() and torch.cuda.device_count()==1

def load():
    p=read(PLAN);assert p['experiment']=='G04-FINAL' and p['seed']==42 and p['weights']==[.5,.5] and p['training_jobs']==1
    for n,h in p['sources'].items():assert sha256(ROOT/n)==h,n
    for n,h in p['artifacts'].items():assert sha256(Path(n))==h,n
    assert sha256(Path(p['source_archive']))==p['source_archive_sha256']
    assert sha256(SUM)==SUMSHA and sha256(SUMRUN/'config.yaml')==SUMCFG
    for role in ['train','valid']:
        _,actual=read_manifest(Path(p[role]['path']));assert actual==p[role]
    assert not set(p['train']['game_ids'])&set(p['valid']['game_ids'])
    return p

def prepare(probe):
    import yaml
    from prepare_relation_run import smoke_rows
    p=load();folder=RUN/('probe' if probe else 'full');folder.mkdir(exist_ok=False)
    cfg=yaml.safe_load((SUMRUN/'config.yaml').read_text())
    for k in ['log_dir','save_dir','work_dir']:cfg['SYSTEM']['paths'][k]=str(folder/k)
    if probe:
        doc=read(Path(p['train']['path']));doc['data']=smoke_rows(doc);manifest=folder/'technical-train.json';write(manifest,doc)
        for role in ['train','valid']:cfg['DATA']['common']['splits'][role]['annotation_path']=str(manifest);cfg['DATA']['common']['splits'][role]['source_path']=str(Path(p['train']['path']).parent)
        cfg['TRAIN']['epochs']=1;cfg['TRAIN']['sampling']['samples_per_class']=32;cfg['TRAIN']['checkpoint']['save_every']=1
    cfg['DATA']['common']['splits']['test']=deepcopy(cfg['DATA']['common']['splits']['valid'])
    path=folder/'config.yaml';path.write_text(yaml.safe_dump(cfg,sort_keys=False))
    audits={r:read_manifest(Path(cfg['DATA']['common']['splits'][r]['annotation_path']))[1] for r in ['train','valid']}
    a=dict(probe=probe,seed=42,aggregation='mean',plan_sha256=sha256(PLAN),config_sha256=sha256(path),**audits)
    write(folder/'manifest-audit.json',a);validate(folder);return folder

def validate(folder):
    import yaml
    p=load();a=read(folder/'manifest-audit.json');cfg=yaml.safe_load((folder/'config.yaml').read_text());base=yaml.safe_load((SUMRUN/'config.yaml').read_text())
    assert a['plan_sha256']==sha256(PLAN) and a['config_sha256']==sha256(folder/'config.yaml') and a['aggregation']=='mean' and a['seed']==42
    assert cfg['MODEL']==base['MODEL'] and cfg['DATA']['inputs']==base['DATA']['inputs'] and cfg['SYSTEM']['reproducibility']==base['SYSTEM']['reproducibility']
    expected=deepcopy(base['TRAIN'])
    if a['probe']:expected['epochs']=1;expected['sampling']['samples_per_class']=32;expected['checkpoint']['save_every']=1
    assert cfg['TRAIN']==expected and cfg['DATA']['common']['splits']['test']==cfg['DATA']['common']['splits']['valid']
    for role in ['train','valid']:
        path=Path(cfg['DATA']['common']['splits'][role]['annotation_path']);_,actual=read_manifest(path);assert actual==a[role]
        if not a['probe']:assert actual==p[role]
        else:assert set(r['id'] for r in read(path)['data'])<=set(r['id'] for r in read(Path(p['train']['path']))['data'])
    return a,p

def submit(args):return subprocess.check_output(['sbatch','--parsable','--account=p201484']+args,text=True).strip().split(';')[0]

def freeze():
    import yaml
    environment();assert not PLAN.exists();assert not RUN.exists() or not any(RUN.iterdir());RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'freeze-claim.json').open('x') as f:json.dump(dict(authorization='User los to fixedG04delivery20261103'),f)
    cpu=REPORT/'integration-cpu-20261103.json';assert read(cpu)['passed'] and read(cpu)['checks'][0]['first_adam_step_exact']
    parent=read(ROOT/'reports/GNN/G05/plan-20261101.json');assert read(ROOT/'reports/GNN/G05/independent-check-20261102.json')['criterion_met']
    cfg=yaml.safe_load((SUMRUN/'config.yaml').read_text());assert sha256(SUM)==SUMSHA and sha256(SUMRUN/'config.yaml')==SUMCFG and cfg['TRAIN']==parent['training_recipe']
    manifests={r:read_manifest(Path(cfg['DATA']['common']['splits'][r]['annotation_path'])) for r in ['train','valid']}
    assert manifests['train'][1]['count']==62159 and manifests['train'][1]['game_count']==45 and manifests['valid'][1]['count']==12091 and manifests['valid'][1]['game_count']==9
    assert not manifests['train'][0]&manifests['valid'][0] and not set(manifests['train'][1]['game_ids'])&set(manifests['valid'][1]['game_ids'])
    names=set(parent['source_hashes'])|{'scripts/final_g04.py','scripts/final_g04_infer.py','scripts/check_g04_final_integration.py','gar_models/fixed_pair.py','gar_models/native_epoch_capture.py','gar_models/validation_capture.py','gar_models/dispatch_capture.py','gar_models/submission_tracking.py','gar_models/submission_io.py','scripts/infer_submission_e01.py','tests/test_fixed_pair.py','tests/test_native_epoch_capture.py','cluster/g04_final_gpu.sbatch','cluster/g04_final_cpu.sbatch','cluster/g04_final_finish.sbatch','reports/DELIVERY/G04/PROTOKOLL.md','reports/DELIVERY/G04/SUBMISSION_FORMAT_CHECK_2026-11-03.md'}
    for n,h in parent['source_hashes'].items():assert sha256(ROOT/n)==h,n
    source=REPORT/'source-20261103.zip'
    with zipfile.ZipFile(source,'x',zipfile.ZIP_DEFLATED,strict_timestamps=False) as z:
        for n in sorted(names):z.write(ROOT/n,n)
    hist=SUM.parent.parent/'65/predictions_valid_epoch_65.json';assert hist.exists()
    assert Path('/data/fs201484/tg12829/sngar-runs/submission-e01-s42-20261027-r2/blind-test/stage-complete.json').is_file()
    assert Path('/data/fs201484/tg12829/sngar-runs/submission-e01-s42-20261027-r2/submission-e01-s42-epoch65.zip').is_file()
    frozen=read(ROOT/'reports/SUBMISSION/E01-s42-r2/candidate-freeze.json')
    assert frozen['checkpoint_sha256']==SUMSHA and frozen['reference_revision']==REV
    p=dict(experiment='G04-FINAL',authorization='User20261103 los:finalize fixedG04pair',seed=42,weights=[.5,.5],training_jobs=1,parameters_per_model=180510,source_archive=str(source),source_archive_sha256=sha256(source),sources={n:sha256(ROOT/n) for n in sorted(names)},artifacts={str(SUM):SUMSHA,str(SUMRUN/'config.yaml'):SUMCFG,str(hist):sha256(hist),str(cpu):sha256(cpu)},sum_checkpoint=str(SUM),sum_history=str(hist),sum_classes=frozen['classes'],train=manifests['train'][1],valid=manifests['valid'][1],osl_revision=REV,run_root=str(RUN),fusion='float64 arithmetic50/50after semantic alignment; alphabetical exact ties',max_training_seconds=10800,max_probe_seconds=900,max_parallel_gpus=1,inference=dict(device='cpu',threads=4,batch_size=32,workers=4,max_seconds=600),existing_blind_stage='/data/fs201484/tg12829/sngar-runs/submission-e01-s42-20261027-r2/blind-test',existing_sum_submission='/data/fs201484/tg12829/sngar-runs/submission-e01-s42-20261027-r2/submission-e01-s42-epoch65.zip',test_scoring=False,new_videos=False)
    write(PLAN,p);load();prepare(True)
    jid=submit(['--time=00:15:00','--output='+str(RUN/'probe-%j.out'),'cluster/g04_final_gpu.sbatch','probe'])
    record=dict(status='PROBE_SUBMITTED',plan=str(PLAN),plan_sha256=sha256(PLAN),probe_job=jid,run_root=str(RUN));write(REPORT/'ACTIVE_EXECUTION.json',record)
    gate=submit(['--dependency=afterok:'+jid,'--output='+str(RUN/'gate-%j.out'),'cluster/g04_final_cpu.sbatch','continue'])
    record['continuation_job']=gate;write(REPORT/'ACTIVE_EXECUTION.json',record);print(json.dumps(record,indent=2),flush=True)

def advance():
    p=load();r=read(RUN/'probe/result.json');proof=read(REPORT/'integration-cuda-20261103.json')
    assert r['complete'] and r['probe'] and r['replay']['passed'] and proof['passed'] and all(c['first_adam_step_exact'] for c in proof['checks'])
    assert sha256(Path(r['checkpoint']))==r['checkpoint_sha256']
    with (RUN/'full-claim.json').open('x') as f:json.dump(dict(plan_sha256=sha256(PLAN),gpu_integration_sha256=sha256(REPORT/'integration-cuda-20261103.json')),f)
    prepare(False)
    jid=submit(['--output='+str(RUN/'full-%j.out'),'cluster/g04_final_gpu.sbatch','full'])
    record=dict(status='FINAL_MEAN_SUBMITTED',plan=str(PLAN),plan_sha256=sha256(PLAN),training_job=jid,run_root=str(RUN));write(REPORT/'ACTIVE_EXECUTION.json',record)
    finish=submit(['--dependency=afterok:'+jid,'--output='+str(RUN/'finish-%j.out'),'cluster/g04_final_finish.sbatch','finish'])
    record['finish_job']=finish;write(REPORT/'ACTIVE_EXECUTION.json',record);print(json.dumps(record,indent=2),flush=True)

def vectors(cfg,path,model,classes,device):
    import numpy as np,torch
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.core.utils.data import tracking_collate_fn
    from opensportslib.core.utils.seed import seed_worker
    from torch.utils.data import DataLoader
    ds=build_dataset(cfg,str(path),None,split='valid');assert not ds.transforms and [ds.label_map[i] for i in range(10)]==classes
    dl=DataLoader(ds,batch_size=32,shuffle=False,num_workers=8,collate_fn=tracking_collate_fn,worker_init_fn=seed_worker,generator=torch.Generator().manual_seed(42),pin_memory=True,persistent_workers=True,prefetch_factor=4)
    ids=[];rows=[];model.eval()
    with torch.inference_mode():
        for b in dl:
            moved={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in b.items()};rows.append(model(moved).softmax(-1).cpu().numpy());ids.extend(b['id'])
    values=np.concatenate(rows);doc={'data':[dict(id=sid,labels={'action':dict(label=classes[int(i)],confidence=float(c))}) for sid,i,c in zip(ids,values.argmax(1),values.max(1),strict=True)]}
    return np.asarray(ids),values,doc

def train(probe):
    import torch,numpy as np
    from opensportslib.apis import ClassificationModel
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.core.trainer.classification_trainer import Trainer_Classification,TrackingTrainerClassification
    from opensportslib.core.utils.seed import set_reproducibility
    from gar_models.aggregation import build_model
    from gar_models.native_epoch_capture import NativeEpochCapture
    from gar_models.dispatch_capture import capture_dispatch,prediction_difference
    from check_role_loader import state_hash
    environment(True);folder=RUN/('probe' if probe else 'full');audit,p=validate(folder);assert not (folder/'started.json').exists()
    if not probe:
        claim=read(RUN/'full-claim.json');assert claim['plan_sha256']==sha256(PLAN) and claim['gpu_integration_sha256']==sha256(REPORT/'integration-cuda-20261103.json')
        assert read(RUN/'probe/result.json')['replay']['passed'] and read(REPORT/'integration-cuda-20261103.json')['passed']
    cfg=ClassificationModel(config=str(folder/'config.yaml')).config
    ds={r:build_dataset(cfg,audit[r]['path'],None,split=r) for r in ['train','valid']};assert ds['train'].label_map==ds['valid'].label_map
    classes=[ds['train'].label_map[i] for i in range(10)];assert classes==p['sum_classes']
    set_reproducibility(42);device=torch.device('cuda');model=build_model(cfg,device,'mean').to(device)
    assert sum(v.numel() for v in model.parameters())==180510 and len(list(model.parameters()))==227 and state_hash(model)=='9a795b8b16525e8b73862e1161f6204ca7fd66d130e99b00ac690e2d81d96d00'
    meta=dict(factory='gar_models.aggregation.build_model',aggregation='mean',variant='original',classes=classes,seed=42,plan_sha256=sha256(PLAN),initial_state_sha256=state_hash(model),parameters=180510)
    write(folder/'started.json',dict(**meta,probe=probe,job_id=os.environ.get('SLURM_JOB_ID')))
    capture=NativeEpochCapture();dispatcher=Trainer_Classification(cfg);began=time.monotonic()
    with capture_dispatch(TrackingTrainerClassification,capture) as calls:native=Path(dispatcher.train(model,ds['train'],ds['valid'])).resolve()
    torch.cuda.synchronize();elapsed=time.monotonic()-began;assert native.is_relative_to(folder) and len(calls)==1 and capture.observations
    old=torch.load(native,map_location='cpu',weights_only=True);selection=capture.select_native(old);assert capture.state_dict is not None
    write(folder/'native-selection-proof.json',selection)
    checkpoint=folder/f'validated-mean-epoch-{capture.epoch}.pt';state=dict(state_dict=capture.state_dict,epoch=capture.epoch,monitor='balanced_accuracy',mode='max',best_metric=capture.metric,gar_model=meta,checkpoint_kind='validated_native_epoch_snapshot_not_training_resume')
    assert all(torch.isfinite(v).all() for v in state['state_dict'].values());torch.save(state,checkpoint)
    history=native.parent.parent/str(capture.epoch)/f'predictions_valid_epoch_{capture.epoch}.json'
    del model,dispatcher,ds,calls,capture;gc.collect();torch.cuda.empty_cache()
    loaded=build_model(cfg,device,'mean').to(device);loaded.load_state_dict(state['state_dict'],strict=True)
    ids,mean,doc=vectors(cfg,Path(audit['valid']['path']),loaded,classes,device);gate=prediction_difference(read(history),doc)
    gate.update(checkpoint_sha256=sha256(checkpoint),epoch=state['epoch']);write(folder/'replay-check.json',gate);write(folder/'validation-replay.json',doc);assert gate['passed']
    assert set(ids.tolist())==read_manifest(Path(audit['valid']['path']))[0]
    result=dict(complete=True,**meta,probe=probe,checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),native_checkpoint=str(native),native_checkpoint_sha256=sha256(native),historical_predictions=str(history),historical_sha256=sha256(history),replay=gate,training_seconds=elapsed,official_validation_used=not probe,official_test_used=False)
    if not probe:
        from gar_models.fixed_pair import CLASSES,align,fuse,predictions
        from analyze_tracking_run import evaluate
        summodel=build_model(cfg,device,'sum').to(device);sumstate=torch.load(SUM,map_location='cpu',weights_only=True);assert sumstate['epoch']==65 and sumstate['monitor']=='balanced_accuracy' and sumstate['mode']=='max'
        summodel.load_state_dict(sumstate['state_dict'],strict=True);si,sp,sd=vectors(cfg,Path(audit['valid']['path']),summodel,p['sum_classes'],device)
        sg=prediction_difference(read(Path(p['sum_history'])),sd);write(folder/'sum-replay-check.json',sg);assert sg['passed']
        order={sid:i for i,sid in enumerate(si.tolist())};assert len(order)==len(ids) and set(order)==set(ids.tolist());sp=sp[[order[sid] for sid in ids.tolist()]]
        pair=dict(candidate='G04-final-s42-fixed50-50',original_plan_sha256=sha256(PLAN),SUM=dict(checkpoint=str(SUM),checkpoint_sha256=SUMSHA,classes=p['sum_classes'],aggregation='sum',epoch=65),MEAN=dict(checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),classes=classes,aggregation='mean',epoch=state['epoch']),classes=list(CLASSES),weights=[.5,.5],tie_policy='alphabetical canonical class order',sum_replay=sg,mean_replay=gate,test_inputs_read=False,test_labels_read=False,selection='Original native BA-selected epochs; no choice based on mixture validation or leaderboard')
        assert not (RUN/'pair-freeze.json').exists();write(RUN/'pair-freeze.json',pair)
        mix=fuse(sp,p['sum_classes'],mean,classes);np.savez_compressed(folder/'validation-vectors.npz',ids=ids,classes=np.asarray(CLASSES),SUM=align(sp,p['sum_classes']),MEAN=align(mean,classes),mixture=mix)
        truth=read(Path(audit['valid']['path']));metrics=dict(SUM=evaluate(truth,sd),MEAN=evaluate(truth,doc),mixture=evaluate(truth,predictions(ids.tolist(),mix)))
        write(folder/'validation-metrics.json',dict(metrics=metrics,known_selection_validation=True,fresh_holdout=False,automatic_model_or_weight_selection=False,pair_freeze_sha256=sha256(RUN/'pair-freeze.json')))
        result.update(pair_freeze_sha256=sha256(RUN/'pair-freeze.json'),sum_replay=sg,validation_vectors_sha256=sha256(folder/'validation-vectors.npz'))
    write(folder/'result.json',result);print(json.dumps(result,indent=2),flush=True)

def finish():
    from final_g04_infer import run
    return run()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['freeze','probe','continue','full','finish']);args=parser.parse_args()
    if args.command=='freeze':freeze()
    elif args.command=='probe':
        from check_g04_final_integration import check
        environment(True);load();check('cuda');train(True)
    elif args.command=='continue':advance()
    elif args.command=='full':train(False)
    else:finish()
