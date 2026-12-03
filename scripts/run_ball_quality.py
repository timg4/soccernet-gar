"""Q03: stock reference training loop, strict replay, then single outer assessment."""
from __future__ import annotations
import argparse
import gc
import gzip
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from prepare_ball_quality_run import FACTORY,validate_q03
from prepare_tracking_run import CLASSES,sha256
from replay_tracking_validation import compare_predictions
from analyze_tracking_run import evaluate,index_rows
from train_tracking import OSL_REVISION


def require_metadata(state,expected):
    if state.get('gar_model')!=expected:raise ValueError('Checkpoint factory, flags, classes or protocol mismatch')
    if not state.get('state_dict'):raise ValueError('No model weights')


def state_hash(model):
    digest=hashlib.sha256()
    for name,value in model.state_dict().items():
        digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_traces(path,source_path):
    with gzip.open(path,'rt') as stream:rows=[json.loads(line) for line in stream]
    traces={r['id']:r['ball_trace'] for r in rows}
    source=index_rows(json.loads(source_path.read_text()))
    if len(rows)!=len(traces) or traces.keys()!=source.keys():raise ValueError('Quality IDs do not cover training source exactly')
    if any(len(trace)!=16 or set(trace)-set('VEMU') for trace in traces.values()):raise ValueError('Invalid quality flags')
    return traces


def inference_loader_settings(options,device):
    # The normalized reference schema may omit pin_memory; match its loader default.
    return {'batch_size':int(options.batch_size),'num_workers':int(options.num_workers),
            'pin_memory':bool(getattr(options,'pin_memory',device.type=='cuda'))}


def infer(config,manifest,traces,variant,model,classes,device):
    import torch
    from torch.utils.data import DataLoader
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.core.utils.data import tracking_collate_fn
    from opensportslib.core.utils.seed import seed_worker
    from gar_models.ball_quality import BallQualityDataset
    # The test slot's media source is pinned to official train. The explicit
    # manifest can only be an audited inner/outer G01 subset, never real test.
    dataset=build_dataset(config,str(manifest),None,split='test')
    options=config.DATA.common.splits.valid.dataloader
    loader=DataLoader(BallQualityDataset(dataset,traces,variant),**inference_loader_settings(options,device),
        shuffle=False,
        worker_init_fn=seed_worker,generator=torch.Generator().manual_seed(42),
        collate_fn=tracking_collate_fn,drop_last=False)
    predictions={'version':'2.0','task':'action_classification','metadata':{'type':'predictions'},'data':[]}
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            moved={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
            probabilities=model(moved).softmax(dim=-1);confidence,indices=probabilities.max(dim=-1)
            for sid,label,conf in zip(batch['id'],indices.tolist(),confidence.tolist(),strict=True):
                predictions['data'].append({'id':sid,'labels':{'action':{'label':classes[label],'confidence':conf}}})
    if index_rows(predictions).keys()!=index_rows(json.loads(manifest.read_text())).keys():
        raise ValueError('Incomplete inference IDs')
    return predictions


def run_all(run,osl_root):
    import torch
    import opensportslib
    from opensportslib.apis import ClassificationModel
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.models.base.tracking import TrackingModel
    from opensportslib.core.trainer.classification_trainer import Trainer_Classification
    from opensportslib.core.utils.seed import set_reproducibility
    from gar_models.ball_quality import BallQualityDataset,BallQualityTrackingModel
    audit,plan=validate_q03(run)
    if (run/'training-started.json').exists():raise ValueError('Run already started; never overwrite or silently restart')
    revision=subprocess.check_output(['git','-C',str(osl_root),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(osl_root),'status','--porcelain','--untracked-files=no'],text=True).strip()
    if revision!=OSL_REVISION or dirty or not Path(opensportslib.__file__).resolve().is_relative_to(osl_root):
        raise ValueError('Expected clean pinned reference checkout')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise ValueError('Exactly one allocated CUDA GPU required')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s',force=True)
    device=torch.device('cuda');set_reproducibility(audit['seed'])
    config=ClassificationModel(config=str(run/'config.yaml')).config
    traces=load_traces(Path(audit['quality_file']),Path(plan['train_manifest_path']))
    datasets={role:build_dataset(config,audit[role]['path'],None,split=role) for role in ('train','valid')}
    classes=[datasets['train'].label_map[i] for i in range(10)]
    if set(classes)!=CLASSES or datasets['train'].label_map!=datasets['valid'].label_map:
        raise ValueError('Inconsistent inner class maps')
    model=BallQualityTrackingModel(TrackingModel(config,device))
    parameters=sum(p.numel() for p in model.parameters())
    if parameters!=plan['parameters_per_variant']:raise ValueError('Unexpected parameter budget')
    metadata={'factory':FACTORY,'variant':audit['variant'],'classes':classes,'feature_order':'VEMU',
              'plan_sha256':audit['plan_sha256'],'quality_file_sha256':audit['quality_file_sha256'],
              'implementation_sha256':audit['implementation_sha256']}
    initial_hash=state_hash(model)
    started={'plan_sha256':audit['plan_sha256'],'variant':audit['variant'],'phase':audit['phase'],
             'fold':audit['fold'],'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'initial_state_sha256':initial_hash,
             'parameters':parameters,'torch':torch.__version__,'gpu':torch.cuda.get_device_properties(0).name,
             'training_loop':'unmodified pinned Trainer_Classification.train',
             'model_metadata':metadata}
    (run/'training-started.json').write_text(json.dumps(started,indent=2))
    wrapped={role:BallQualityDataset(dataset,traces,audit['variant']) for role,dataset in datasets.items()}
    # This dispatcher constructs the reference sampler, loaders, optimizer,
    # scheduler and TrackingTrainerClassification without project overrides.
    dispatcher=Trainer_Classification(config)
    checkpoint=Path(dispatcher.train(model,wrapped['train'],wrapped['valid'],rank=0,world_size=1)).resolve()
    if not checkpoint.is_relative_to(run):raise ValueError('Checkpoint leaves run directory')
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if state.get('monitor')!='balanced_accuracy':raise ValueError('Wrong checkpoint selection')
    if not all(torch.isfinite(v).all().item() for v in state['state_dict'].values()):raise ValueError('Nonfinite selected weights')
    # Selection has finished. Add explicit factory provenance without changing
    # weights/optimizer state or influencing the preceding training trajectory.
    state['gar_model']=metadata
    temporary=checkpoint.with_suffix('.q03.tmp');torch.save(state,temporary);temporary.replace(checkpoint)
    checkpoint_hash=sha256(checkpoint)
    del dispatcher,wrapped,datasets,model
    gc.collect();torch.cuda.empty_cache()
    require_metadata(state,metadata)
    reloaded=BallQualityTrackingModel(TrackingModel(config,device)).to(device)
    reloaded.load_state_dict(state['state_dict'],strict=True)
    replayed=infer(config,Path(audit['valid']['path']),traces,audit['variant'],reloaded,classes,device)
    replay_dir=run/'validation-replay';replay_dir.mkdir(exist_ok=False)
    (replay_dir/'predictions.json').write_text(json.dumps(replayed))
    historical=checkpoint.parent.parent/str(state['epoch'])/f"predictions_valid_epoch_{state['epoch']}.json"
    comparison=compare_predictions(json.loads(Path(audit['valid']['path']).read_text()),
                                   json.loads(historical.read_text()),replayed)
    replay={'label_mismatches':comparison['label_mismatches'],
            'max_confidence_difference':comparison['max_confidence_difference'],
            'passed':comparison['label_mismatches']==0 and comparison['max_confidence_difference']<=1e-6,
            'checkpoint_sha256':checkpoint_hash,'epoch':state['epoch'],'plan_sha256':audit['plan_sha256']}
    # Do not turn undertrained functional-smoke scores into a model comparison.
    if audit['phase']=='q03_full':replay['metrics']=comparison['metrics']
    (replay_dir/'replay-check.json').write_text(json.dumps(replay,indent=2))
    if not replay['passed']:raise ValueError('Checkpoint does not reproduce inner selection predictions')
    # Freeze the selected checkpoint and successful inner replay before loading
    # any outer assessment clip.
    assessment_dir=run/'assessment';assessment_dir.mkdir(exist_ok=False)
    frozen={'checkpoint':str(checkpoint),'checkpoint_sha256':checkpoint_hash,'selected_using':'inner selection games only',
            'assessment_manifest_sha256':audit['assessment']['sha256'],'plan_sha256':audit['plan_sha256'],
            'inner_replay_passed':True}
    (assessment_dir/'frozen-checkpoint.json').write_text(json.dumps(frozen,indent=2))
    outer=infer(config,Path(audit['assessment']['path']),traces,audit['variant'],reloaded,classes,device)
    (assessment_dir/'predictions.json').write_text(json.dumps(outer))
    if sha256(checkpoint)!=checkpoint_hash:raise ValueError('Selected checkpoint changed during assessment')
    assessment=dict(frozen,phase=audit['phase'],fold=audit['fold'],variant=audit['variant'],
                    protocol_sha256=audit['protocol_sha256'],official_validation_used=False,official_test_used=False)
    if audit['phase']=='q03_full':assessment['metrics']=evaluate(json.loads(Path(audit['assessment']['path']).read_text()),outer)
    else:assessment['functional_assessment_ids_checked']=len(outer['data'])
    (assessment_dir/'report.json').write_text(json.dumps(assessment,indent=2))
    result={'complete':True,'phase':audit['phase'],'variant':audit['variant'],'fold':audit['fold'],
            'plan_sha256':audit['plan_sha256'],'checkpoint':str(checkpoint),'checkpoint_sha256':checkpoint_hash,
            'parameters':parameters,'initial_state_sha256':initial_hash,'validation_replay_passed':True,
            'label_mismatches':replay['label_mismatches'],'max_confidence_difference':replay['max_confidence_difference'],
            'assessment_completed_once':True,'official_validation_used':False,'official_test_used':False}
    (run/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--osl-root',type=Path,required=True)
    a=p.parse_args();run_all(a.run_dir.resolve(),a.osl_root.resolve())
