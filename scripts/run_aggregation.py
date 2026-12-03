"""G03: original trainer and role dataset; only the GIN neighbor reducer becomes MEAN."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from aggregation_experiment import validate
from prepare_tracking_run import sha256
from check_role_loader import state_hash
from analyze_tracking_run import evaluate,index_rows


def infer(config,manifest,tables,variant,model,classes,device):
    from torch.utils.data import DataLoader
    from opensportslib.core.utils.data import tracking_collate_fn
    from opensportslib.core.utils.seed import seed_worker
    from gar_models.role_dataset import RoleTrackingDataset
    dataset=RoleTrackingDataset(config,str(manifest),tables,variant,'valid')
    assert [dataset.label_map[i] for i in range(10)]==classes and not dataset.transforms
    opts=config.DATA.common.splits.valid.dataloader;workers=int(opts.num_workers)
    loader=DataLoader(dataset,batch_size=int(opts.batch_size),shuffle=False,num_workers=workers,
                      collate_fn=tracking_collate_fn,worker_init_fn=seed_worker,generator=torch.Generator().manual_seed(42),
                      pin_memory=True,persistent_workers=workers>0,prefetch_factor=4 if workers else None)
    predictions={'data':[]};model.eval()
    with torch.inference_mode():
        for batch in loader:
            moved={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
            confidence,labels=model(moved).softmax(-1).max(-1)
            for sid,k,p in zip(batch['id'],labels.tolist(),confidence.tolist()):
                predictions['data'].append({'id':sid,'labels':{'action':{'label':classes[k],'confidence':p}}})
    assert index_rows(predictions).keys()==index_rows(json.loads(manifest.read_text())).keys()
    return predictions


def run_one(run,osl_root):
    import opensportslib
    from opensportslib.apis import ClassificationModel
    from gar_models.aggregation import build_model
    import torch_geometric
    from opensportslib.core.trainer.classification_trainer import Trainer_Classification
    from opensportslib.core.utils.seed import set_reproducibility
    from gar_models.role_dataset import RoleTrackingDataset
    from gar_models.role_tables import RoleTables
    audit,plan=validate(run)
    integration=json.loads(Path(plan['integration']).read_text())
    assert str(torch.__version__)==integration['torch'] and torch_geometric.__version__==integration['pyg']
    assert audit['aggregation']==plan['aggregation']=='mean'
    if (run/'started.json').exists():raise ValueError('Never overwrite/restart a begun role run')
    assert subprocess.check_output(['git','-C',str(osl_root),'rev-parse','HEAD'],text=True).strip()==plan['osl_revision']
    assert not subprocess.check_output(['git','-C',str(osl_root),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assert Path(opensportslib.__file__).resolve().is_relative_to(osl_root)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    if audit['phase']=='full':
        proof=json.loads((Path(plan['run_root'])/'smoke-proof.json').read_text())
        assert proof['passed'] and proof['plan_sha256']==audit['plan_sha256']
        for check in proof['checks']:
            assert sha256(Path(check['checkpoint']))==check['checkpoint_sha256']
    cfg=ClassificationModel(config=str(run/'config.yaml')).config
    tables=RoleTables(plan['role_audit'],plan['role_audit_sha256'])
    datasets={role:RoleTrackingDataset(cfg,audit[role]['path'],tables,audit['variant'],role) for role in ['train','valid']}
    assert datasets['train'].label_map==datasets['valid'].label_map
    classes=[datasets['train'].label_map[i] for i in range(10)]
    set_reproducibility(42);device=torch.device('cuda');model=build_model(cfg,device,'mean').to(device)
    assert sum(p.numel() for p in model.parameters())==plan['parameters'] and state_hash(model)==plan['initial_state_sha256']
    metadata=dict(factory='gar_models.aggregation.build_model',aggregation='mean',base_factory='opensportslib.models.base.tracking.TrackingModel',data_factory='gar_models.role_dataset.RoleTrackingDataset',
                  variant=audit['variant'],classes=classes,plan_sha256=audit['plan_sha256'],role_audit_sha256=plan['role_audit_sha256'],
                  implementation_sha256=plan['implementation_sha256'],initial_state_sha256=plan['initial_state_sha256'])
    (run/'started.json').write_text(json.dumps(dict(plan_sha256=audit['plan_sha256'],phase=audit['phase'],fold=audit['fold'],
        variant=audit['variant'],initial_state_sha256=state_hash(model),model_metadata=metadata),indent=2))
    dispatcher=Trainer_Classification(cfg)
    torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    checkpoint=Path(dispatcher.train(model,datasets['train'],datasets['valid'])).resolve()
    torch.cuda.synchronize();seconds=time.monotonic()-start;peak=torch.cuda.max_memory_allocated()
    assert checkpoint.is_relative_to(run)
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert state['monitor']=='balanced_accuracy' and state['mode']=='max' and all(torch.isfinite(v).all() for v in state['state_dict'].values())
    state['gar_model']=metadata;temporary=checkpoint.with_suffix('.roles.tmp');torch.save(state,temporary);temporary.replace(checkpoint)
    checksum=sha256(checkpoint)
    del dispatcher,datasets,model;gc.collect();torch.cuda.empty_cache()
    assert state['gar_model']['aggregation']=='mean'
    loaded=build_model(cfg,device,'mean').to(device);loaded.load_state_dict(state['state_dict'],strict=True);loaded.eval()
    replay=infer(cfg,Path(audit['valid']['path']),tables,audit['variant'],loaded,classes,device)
    historical=checkpoint.parent.parent/str(state['epoch'])/f'predictions_valid_epoch_{state["epoch"]}.json'
    old=index_rows(json.loads(historical.read_text()));new=index_rows(replay);assert old.keys()==new.keys()
    mismatches=sum(old[s]['labels']['action']['label']!=new[s]['labels']['action']['label'] for s in old)
    delta=max(abs(old[s]['labels']['action']['confidence']-new[s]['labels']['action']['confidence']) for s in old)
    assert mismatches==0 and delta<=1e-6
    target=run/'validation-replay';target.mkdir();(target/'predictions.json').write_text(json.dumps(replay))
    replay_check=dict(passed=True,label_mismatches=mismatches,max_confidence_difference=delta,checkpoint_sha256=checksum,epoch=state['epoch'])
    (target/'replay-check.json').write_text(json.dumps(replay_check,indent=2))
    if audit['phase']=='full':
        assessment=run/'assessment';assessment.mkdir()
        frozen=dict(checkpoint=str(checkpoint),checkpoint_sha256=checksum,plan_sha256=audit['plan_sha256'],
                    assessment_manifest_sha256=audit['assessment']['sha256'],inner_replay_passed=True,selected_using='inner selection games only')
        (assessment/'frozen-checkpoint.json').write_text(json.dumps(frozen,indent=2))
        predictions=infer(cfg,Path(audit['assessment']['path']),tables,audit['variant'],loaded,classes,device)
        (assessment/'predictions.json').write_text(json.dumps(predictions))
        report=dict(frozen,metrics=evaluate(json.loads(Path(audit['assessment']['path']).read_text()),predictions),
                    variant=audit['variant'],fold=audit['fold'],official_validation_used=False,official_test_used=False)
        (assessment/'report.json').write_text(json.dumps(report,indent=2))
    assert sha256(checkpoint)==checksum
    result=dict(complete=True,aggregation='mean',phase=audit['phase'],variant=audit['variant'],fold=audit['fold'],plan_sha256=audit['plan_sha256'],
                checkpoint=str(checkpoint),checkpoint_sha256=checksum,initial_state_sha256=plan['initial_state_sha256'],parameters=180510,
                replay=replay_check,training_seconds=seconds,peak_allocated_gpu_bytes=peak,outer_assessment_performed=audit['phase']=='full',
                official_validation_used=False,official_test_used=False)
    (run/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
    del loaded,state,tables;gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path);p.add_argument('--ledger',type=Path);p.add_argument('--osl-root',type=Path,required=True);a=p.parse_args()
    assert bool(a.run_dir)!=bool(a.ledger)
    paths=[a.run_dir] if a.run_dir else [Path(line) for line in a.ledger.read_text().splitlines()]
    for run in paths:run_one(run.resolve(),a.osl_root.resolve())
