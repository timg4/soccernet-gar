"""G09: original SUM GIN versus local two-team temporal duel residual."""
import argparse
from copy import deepcopy
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'scripts'))
from prepare_tracking_run import sha256, read_manifest

REPORT = ROOT/'reports/GNN/G09'
RUNROOT = Path('/data/fs201484/tg12829/sngar-runs/g09-duel-20261110-r1')
PARENT = ROOT/'reports/GNN/G02/plan-2026-10-29.json'
PARENT_SHA = 'a0cc81f4d663f7528ca1795cffce7536b2aa75d0dc033dd3c5d15fb5cd47145f'
SEEDS = (42,)
REDUCTIONS = ('original', 'duel')

def read(path): return json.loads(Path(path).read_text())
def write(path, obj): Path(path).write_text(json.dumps(obj, indent=2))
def load(path):
    p=read(path)
    assert p['experiment']=='G09' and p['seeds']==list(SEEDS)
    for name,h in p['source_hashes'].items(): assert sha256(ROOT/name)==h, name
    assert sha256(PARENT)==PARENT_SHA
    assert sha256(Path(p['protocol_path']))==p['protocol_sha256']
    assert sha256(Path(p['role_audit']))==p['role_audit_sha256']
    assert sha256(Path(p['source_archive']))==p['source_archive_sha256']
    assert sha256(Path(p['integration']))==p['integration_sha256']
    assert sha256(Path(p['independent_cpu_check']))==p['independent_cpu_check_sha256']
    for name,h in p['controls']['hashes'].items():assert sha256(Path(name))==h
    return p

def prepare(path, seed, fold, reduction, probe=False):
    import yaml
    from prepare_grouped_validation import prepare_run
    from prepare_relation_run import smoke_rows
    p=load(path)
    assert seed in SEEDS and fold in range(3) and reduction in REDUCTIONS
    run=Path(p['run_root'])/('probe' if probe else 'full')/f's{seed}-f{fold}-{reduction}'
    a=prepare_run(Path(p['protocol_path']),fold,'balanced_accuracy',run)
    c=yaml.safe_load((run/'config.yaml').read_text())
    c['SYSTEM']['reproducibility']['seed']=seed
    if probe:
        for role in ('train','valid'):
            d=read(a[role]['path']); d['data']=smoke_rows(d)
            target=run/f'probe-{role}.json';write(target,d)
            _,a[role]=read_manifest(target)
            c['DATA']['common']['splits'][role]['annotation_path']=str(target)
        c['TRAIN']['epochs']=1;c['TRAIN']['sampling']['samples_per_class']=32
        c['TRAIN']['checkpoint']['save_every']=1
    c['DATA']['common']['splits']['test']=deepcopy(c['DATA']['common']['splits']['valid'])
    (run/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    a.update(experiment='G09',seed=seed,fold=fold,reduction=reduction,probe=probe,
             plan=str(path),plan_sha256=sha256(path),config_sha256=sha256(run/'config.yaml'))
    write(run/'manifest-audit.json',a)
    return run

def validate(run):
    import yaml
    a=read(run/'manifest-audit.json');p=load(a['plan'])
    assert a['experiment']=='G09' and sha256(Path(a['plan']))==a['plan_sha256']
    assert a['seed'] in SEEDS and a['reduction'] in REDUCTIONS and a['fold'] in range(3)
    assert sha256(run/'config.yaml')==a['config_sha256']
    c=yaml.safe_load((run/'config.yaml').read_text());ref=yaml.safe_load((ROOT/'configs/upstream_tracking.yaml').read_text())
    assert c['MODEL']==ref['MODEL'] and c['DATA']['inputs']==ref['DATA']['inputs']
    recipe=deepcopy(p['training_recipe'])
    if a['probe']:recipe['epochs']=1;recipe['sampling']['samples_per_class']=32;recipe['checkpoint']['save_every']=1
    assert c['TRAIN']==recipe and c['SYSTEM']['reproducibility']['seed']==a['seed']
    protocol=read(p['protocol_path'])
    for role in ('train','valid'):
        _,actual=read_manifest(Path(a[role]['path']));assert actual==a[role]
        expected=read(protocol['folds'][a['fold']]['splits'][role]['path'])['data']
        if a['probe']:
            from prepare_relation_run import smoke_rows
            expected=smoke_rows({'data':expected})
        assert read(a[role]['path'])['data']==expected
        assert c['DATA']['common']['splits'][role]['annotation_path']==a[role]['path']
        assert c['DATA']['common']['splits'][role]['source_path']==protocol['media_source']
    assert a['assessment']==protocol['folds'][a['fold']]['splits']['assessment']
    assert c['DATA']['common']['splits']['test']==c['DATA']['common']['splits']['valid']
    return a,p

def freeze():
    import torch
    import torch_geometric
    from prepare_grouped_validation import validate_protocol
    assert str(torch.__version__)=='2.12.1+cu130' and torch_geometric.__version__=='2.8.1'
    assert sha256(PARENT)==PARENT_SHA
    parent=read(PARENT);protocol=validate_protocol(Path(parent['protocol_path']))
    integration=REPORT/'integration-cpu-20261110.json';assert read(integration)['passed']
    g05=read(ROOT/'reports/GNN/G05/independent-check-20261102.json');assert g05['passed'] and g05['criterion_met']
    g07=read(ROOT/'reports/GNN/G07/independent-check-20261102.json');assert g07['passed'] and not g07['criterion_met']
    REPORT.mkdir(parents=True,exist_ok=True);RUNROOT.mkdir(parents=True,exist_ok=True)
    path=REPORT/'plan-20261110.json'
    assert not path.exists() and not (RUNROOT/'submission-claimed.json').exists()
    independent=REPORT/'independent-cpu-check-20261110.json'
    assert read(independent)['passed'] and read(independent)['fitted_models']==0
    for n,h in read(integration)['implementation_sha256'].items():assert sha256(ROOT/n)==h,n
    names=set(parent['implementation_sha256'])|{
        'scripts/duel_experiment.py','cluster/duel_experiment.sbatch','cluster/duel_experiment_cpu.sbatch',
        'gar_models/duel_readout.py','gar_models/validation_capture.py','gar_models/native_epoch_capture.py','gar_models/dispatch_capture.py','tests/test_native_epoch_capture.py',
        'scripts/run_aggregation.py','scripts/aggregation_experiment.py','scripts/check_duel_integration.py','scripts/duel_summary.py','tests/test_duel_readout.py','reports/GNN/G09/PROTOKOLL.md',
        'scripts/check_duel_gpu.py','scripts/export_duel_evidence.py','scripts/check_duel_results.py','scripts/check_duel_execution.py','tests/test_duel_execution.py','tests/test_dispatch_capture.py','scripts/check_duel_cpu_evidence.py'}
    # Bind every frozen parent implementation rather than quietly replacing it.
    for name,h in parent['implementation_sha256'].items():assert sha256(ROOT/name)==h,name
    assert not (REPORT/'source-20261110.zip').exists()
    with (RUNROOT/'freeze-claim.json').open('x') as f:json.dump(dict(parent_plan_sha256=PARENT_SHA),f)
    archive=REPORT/'source-20261110.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,strict_timestamps=False) as z:
        for name in sorted(names):z.write(ROOT/name,name)
    from duel_summary import freeze_controls
    controls=freeze_controls()
    p=dict(controls=controls,integration=str(integration),integration_sha256=sha256(integration),independent_cpu_check=str(independent),independent_cpu_check_sha256=sha256(independent),experiment='G09',authorization='User 2026-11-10: direct-duel hypothesis, controlled six-fit GNN comparison, ja lets go; prior autonomous research authorization',
        seeds=list(SEEDS),reductions=list(REDUCTIONS),run_root=str(RUNROOT),
        protocol_path=parent['protocol_path'],protocol_sha256=sha256(Path(parent['protocol_path'])),
        role_audit=parent['role_audit'],role_audit_sha256=parent['role_audit_sha256'],
        training_recipe=parent['training_recipe'],osl_revision=parent['osl_revision'],
        source_hashes={n:sha256(ROOT/n) for n in sorted(names)},source_archive=str(archive),source_archive_sha256=sha256(archive),
        criterion='Duel-original: BA>0, at least2/3 folds positive, lower95%gameCI>0, TACKLE recall>0 and F1>=0 delta; fixed Duel+oldMEAN 50/50 minus G04: BA>=0.5pp, at least2/3 folds positive, TACKLE recall>0 and F1>=0 delta.',
        weights=None,bootstrap_seed=20261110,bootstrap_repeats=10000,
        resources=dict(max_gpu_hours=18,full_jobs=6,full_seconds_each=10500,probe_seconds=900,max_parallel_gpus=2),
        official_validation_used=False,official_test_used=False)
    write(path,p);load(path)
    write(RUNROOT/'submission-claimed.json',dict(plan=str(path),plan_sha256=sha256(path)))
    probes=[prepare(path,42,0,r,True) for r in REDUCTIONS]
    (RUNROOT/'probe-ledger.txt').write_text('\n'.join(map(str,probes))+'\n')
    jid=submit(['--time=00:15:00','--output='+str(RUNROOT/'probe-%j.out'),
        'cluster/duel_experiment.sbatch','probe',str(path)])
    record=dict(status='PROBE_SUBMITTED',plan=str(path),plan_sha256=sha256(path),probe_job=jid,run_root=str(RUNROOT))
    write(REPORT/'ACTIVE_EXECUTION.json',record)
    gate=submit(['--dependency=afterok:'+jid,'--output='+str(RUNROOT/'gate-%j.out'),
        'cluster/duel_experiment_cpu.sbatch','continue',str(path)])
    record['continuation_job']=gate;write(REPORT/'ACTIVE_EXECUTION.json',record)
    print((REPORT/'ACTIVE_EXECUTION.json').read_text(),flush=True)

def submit(args):
    result=subprocess.check_output(['sbatch','--parsable','--account=p201484']+args,text=True).strip()
    with (RUNROOT/'submissions.jsonl').open('a') as f:f.write(json.dumps(dict(arguments=args,scheduler_response=result))+'\n')
    jid=result.split(';')[0];assert jid.isdigit(),'Job may exist: inspect recorded scheduler response, never resubmit blindly'
    return jid

def advance(path):
    p=load(path);root=Path(p['run_root'])
    for reduction in REDUCTIONS:
        r=read(root/'probe'/f's42-f0-{reduction}'/'result.json')
        assert r['complete'] and r['replay']['passed'] and r['probe'] and r['plan_sha256']==sha256(path)
        assert sha256(Path(r['checkpoint']))==r['checkpoint_sha256']
    with (root/'full-claimed.json').open('x') as f:json.dump(dict(plan_sha256=sha256(path)),f)
    runs=[prepare(path,s,f,r) for s in SEEDS for f in range(3) for r in REDUCTIONS]
    (root/'full-ledger.txt').write_text('\n'.join(map(str,runs))+'\n')
    assert read(root/'gpu-identity.json')['passed'] and read(root/'gpu-identity.json')['plan_sha256']==sha256(path)
    assert read(root/'gpu-identity.json')['source_sha256']==p['source_hashes']['scripts/check_duel_gpu.py']
    array=submit(['--array=0-5%2','--output='+str(root/'full-%A_%a.out'),'cluster/duel_experiment.sbatch','full',str(path)])
    record=dict(status='FULL_ARRAY_SUBMITTED',plan=str(path),plan_sha256=sha256(path),array_job=array,run_root=str(root))
    write(REPORT/'ACTIVE_EXECUTION.json',record)
    summary=submit(['--dependency=afterok:'+array,'--output='+str(root/'summary-%j.out'),'cluster/duel_experiment_cpu.sbatch','summary',str(path)])
    record['summary_job']=summary;write(REPORT/'ACTIVE_EXECUTION.json',record)

def probabilities(cfg, manifest, tables, model, classes, device):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from opensportslib.core.utils.data import tracking_collate_fn
    from opensportslib.core.utils.seed import seed_worker
    from gar_models.role_dataset import RoleTrackingDataset
    ds=RoleTrackingDataset(cfg,str(manifest),tables,'original','valid')
    assert [ds.label_map[i] for i in range(10)]==classes and not ds.transforms
    opts=cfg.DATA.common.splits.valid.dataloader;workers=int(opts.num_workers)
    loader=DataLoader(ds,batch_size=int(opts.batch_size),shuffle=False,num_workers=workers,collate_fn=tracking_collate_fn,
        worker_init_fn=seed_worker,generator=torch.Generator().manual_seed(42),pin_memory=True,
        persistent_workers=workers>0,prefetch_factor=4 if workers else None)
    ids=[];vectors=[];model.eval()
    with torch.inference_mode():
        for b in loader:
            moved={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in b.items()}
            prob=model(moved).softmax(-1).cpu().numpy();ids.extend(b['id']);vectors.append(prob)
    return np.asarray(ids),np.concatenate(vectors)

def run_one(run):
    import torch
    import torch_geometric
    import opensportslib
    import numpy as np
    from opensportslib.apis import ClassificationModel
    from opensportslib.core.trainer.classification_trainer import Trainer_Classification,TrackingTrainerClassification
    from opensportslib.core.utils.seed import set_reproducibility
    from gar_models.role_dataset import RoleTrackingDataset
    from gar_models.role_tables import RoleTables
    from gar_models.duel_readout import build_model
    from gar_models.native_epoch_capture import NativeEpochCapture
    from gar_models.dispatch_capture import capture_dispatch,prediction_difference
    from check_role_loader import state_hash
    from run_aggregation import infer
    a,p=validate(run);assert not (run/'started.json').exists()
    if not a['probe']:
        for reduction in REDUCTIONS:
            proof=read(Path(p['run_root'])/'probe'/f's42-f0-{reduction}'/'result.json')
            assert proof['complete'] and proof['probe'] and proof['replay']['passed'] and proof['plan_sha256']==a['plan_sha256']
            assert sha256(Path(proof['checkpoint']))==proof['checkpoint_sha256']
    osl=Path('/data/fs201484/tg12829/software/opensportslib-gar')
    assert subprocess.check_output(['git','-C',str(osl),'rev-parse','HEAD'],text=True).strip()==p['osl_revision']
    assert not subprocess.check_output(['git','-C',str(osl),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assert Path(opensportslib.__file__).resolve().is_relative_to(osl)
    assert str(torch.__version__)=='2.12.1+cu130' and torch_geometric.__version__=='2.8.1'
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    cfg=ClassificationModel(config=str(run/'config.yaml')).config
    tables=RoleTables(p['role_audit'],p['role_audit_sha256'])
    datasets={r:RoleTrackingDataset(cfg,a[r]['path'],tables,'original',r) for r in ('train','valid')}
    assert datasets['train'].label_map==datasets['valid'].label_map
    classes=[datasets['train'].label_map[i] for i in range(10)]
    set_reproducibility(a['seed']);device=torch.device('cuda')
    model=build_model(cfg,device,a['reduction']).to(device)
    assert sum(v.numel() for v in model.parameters())==(180510 if a['reduction']=='original' else 182782)
    initial=state_hash(model)
    assert state_hash(model if a['reduction']=='original' else model.base)==read(PARENT)['initial_state_sha256']
    set_reproducibility(a['seed']);control=build_model(cfg,device,'original').to(device)
    assert state_hash(control)==state_hash(model if a['reduction']=='original' else model.base)
    del control
    # Reset after the independent reconstruction so native training begins at its normal post-init RNG state.
    set_reproducibility(a['seed']);model=build_model(cfg,device,a['reduction']).to(device)
    metadata=dict(factory='gar_models.duel_readout.build_model',duel_mode=a['reduction'],neighbour_aggregation='sum',base_initial_state_sha256=state_hash(model if a['reduction']=='original' else model.base),experiment='G09',seed=a['seed'],fold=a['fold'],aggregation=a['reduction'],variant='original',classes=classes,
        plan_sha256=a['plan_sha256'],initial_state_sha256=initial,role_audit_sha256=p['role_audit_sha256'])
    write(run/'started.json',metadata)
    capture=NativeEpochCapture();dispatcher=Trainer_Classification(cfg);start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    with capture_dispatch(TrackingTrainerClassification,capture) as calls:
        native=Path(dispatcher.train(model,datasets['train'],datasets['valid'])).resolve()
    torch.cuda.synchronize();seconds=time.monotonic()-start
    assert native.is_relative_to(run) and len(calls)==1 and capture.observations
    old=torch.load(native,map_location='cpu',weights_only=True)
    selection=capture.select_native(old)
    write(run/'native-selection-proof.json',selection)
    write(run/'training-history-index.json',{str(k):dict(metric=v['metric']) for k,v in capture.observations.items()})
    checkpoint=run/f'validated-best-epoch-{capture.epoch}.pt'
    state=dict(state_dict=capture.state_dict,epoch=capture.epoch,monitor='balanced_accuracy',mode='max',best_metric=capture.metric,
        gar_model=metadata,checkpoint_kind='validated_inference_snapshot_not_training_resume')
    assert all(torch.isfinite(v).all() for v in state['state_dict'].values())
    torch.save(state,checkpoint);checksum=sha256(checkpoint)
    history=native.parent.parent/str(capture.epoch)/f'predictions_valid_epoch_{capture.epoch}.json'
    del model,dispatcher,datasets,calls,capture;gc.collect();torch.cuda.empty_cache()
    loaded=build_model(cfg,device,a['reduction']).to(device);loaded.load_state_dict(state['state_dict'],strict=True);loaded.eval()
    replay=infer(cfg,Path(a['valid']['path']),tables,'original',loaded,classes,device)
    write(run/'inner-replay.json',replay)
    gate=prediction_difference(read(history),replay);gate.update(checkpoint_sha256=checksum,epoch=state['epoch'])
    write(run/'replay-check.json',gate);assert gate['passed'],'Stop before outer assessment: inner replay failed'
    probabilities_sha=None
    if not a['probe']:
        write(run/'assessment-frozen.json',dict(checkpoint_sha256=checksum,manifest_sha256=a['assessment']['sha256'],inner_replay_passed=True))
        ids,probs=probabilities(cfg,Path(a['assessment']['path']),tables,loaded,classes,device)
        assert len(ids)==len(set(ids))==a['assessment']['count'] and np.isfinite(probs).all()
        assert set(ids)==read_manifest(Path(a['assessment']['path']))[0]
        np.savez_compressed(run/'probabilities.npz',ids=ids,classes=np.asarray(classes),probabilities=probs)
        probabilities_sha=sha256(run/'probabilities.npz')
    assert sha256(checkpoint)==checksum
    write(run/'result.json',dict(complete=True,**metadata,probe=a['probe'],checkpoint=str(checkpoint),checkpoint_sha256=checksum,
        replay=gate,training_seconds=seconds,native_checkpoint=str(native),native_checkpoint_sha256=sha256(native),
        historical_predictions=str(history),historical_sha256=sha256(history),probabilities_sha256=probabilities_sha,official_validation_used=False,official_test_used=False))
    print((run/'result.json').read_text(),flush=True)

def summarize(path):
    from duel_summary import summarize as report
    return report(path)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['freeze','probe','full','continue','summary'])
    parser.add_argument('path',nargs='?',type=Path);args=parser.parse_args()
    if args.command=='freeze':freeze()
    elif args.command=='continue':advance(args.path.resolve())
    elif args.command=='summary':summarize(args.path.resolve())
    elif args.command=='probe':
        import os
        environment=os.environ.copy();environment['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        subprocess.run([sys.executable,str(ROOT/'scripts/check_duel_gpu.py'),str(args.path.resolve())],env=environment,check=True)
        for run in (RUNROOT/'probe-ledger.txt').read_text().splitlines():run_one(Path(run))
    else:
        import os
        run=(RUNROOT/'full-ledger.txt').read_text().splitlines()[int(os.environ['SLURM_ARRAY_TASK_ID'])];run_one(Path(run))
