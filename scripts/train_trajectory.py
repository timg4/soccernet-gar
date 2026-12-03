"""Train and replay an explicit project model using the pinned trainer loop."""
from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path
import subprocess
import sys
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from prepare_tracking_run import sha256
from train_tracking import OSL_REVISION
from check_trajectory_prototype import validate_structure
from analyze_tracking_run import index_rows
from replay_tracking_validation import compare_predictions
from gar_models.trajectory import TrackingWithTrajectory
from gar_models.data import AlignedTrackingDataset,trajectory_collate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--osl-root',type=Path,required=True)
    args=p.parse_args();run=args.run_dir.resolve()
    audit=json.loads((run/'manifest-audit.json').read_text())
    if (run/'result.json').exists():raise ValueError('This run already completed')
    if audit.get('factory')!='gar_models.trajectory.TrackingWithTrajectory':raise ValueError('Wrong model factory')
    for path,expected in [(run/'config.yaml',audit['config_sha256']),
                          (ROOT/'gar_models/trajectory.py',audit['implementation_sha256']),
                          (ROOT/'gar_models/data.py',audit['data_adapter_sha256']),
                          (Path(audit['structure_report']),audit['structure_report_sha256']),
                          (Path(audit['prototype_check']),audit['prototype_check_sha256'])]:
        if sha256(path)!=expected:raise ValueError(f'Changed audited input: {path}')
    for split in ('train','valid'):
        if sha256(Path(audit[split]['path']))!=audit[split]['sha256']:raise ValueError('Changed data manifest')
    revision=subprocess.check_output(['git','-C',str(args.osl_root),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(args.osl_root),'status','--porcelain','--untracked-files=no'],text=True).strip()
    if revision!=OSL_REVISION or dirty:raise RuntimeError('Expected clean pinned reference checkout')
    structure=json.loads(Path(audit['structure_report']).read_text());validate_structure(structure,audit)
    import torch
    import opensportslib
    from torch.utils.data import DataLoader,WeightedRandomSampler
    from opensportslib.apis import ClassificationModel
    from opensportslib.models.base.tracking import TrackingModel
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.core.utils.seed import seed_worker,set_reproducibility
    from opensportslib.core.optimizer.builder import build_optimizer
    from opensportslib.core.scheduler.builder import build_scheduler
    from opensportslib.core.loss.builder import build_criterion
    from opensportslib.core.trainer.classification_trainer import TrackingTrainerClassification
    if not Path(opensportslib.__file__).resolve().is_relative_to(args.osl_root.resolve()):raise RuntimeError('Wrong installed reference')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Exactly one CUDA GPU required')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(levelname)s | %(message)s',force=True)
    set_reproducibility(audit['seed'])
    config=ClassificationModel(config=str(run/'config.yaml')).config
    document=yaml.safe_load((run/'config.yaml').read_text())
    model=TrackingWithTrajectory(TrackingModel(config,torch.device('cuda')),audit['model_variant']).cuda()
    datasets={s:build_dataset(config,audit[s]['path'],None,split=s) for s in ('train','valid')}
    sampling=document['TRAIN']['sampling']
    if not sampling['use_weighted_sampler'] or sampling['use_weighted_loss']:
        raise ValueError('This comparison requires reference weighted sampling and unweighted loss')
    generator=torch.Generator().manual_seed(audit['seed'])
    sampler=WeightedRandomSampler(datasets['train'].get_sample_weights(),
                                  sampling['samples_per_class']*10,replacement=True,generator=generator)
    loaders={}
    for split in ('train','valid'):
        settings=document['DATA']['common']['splits'][split]['dataloader'];workers=settings['num_workers']
        options={'num_workers':workers,'pin_memory':settings.get('pin_memory',True),
                 'worker_init_fn':seed_worker,'generator':generator,'drop_last':split=='train'}
        if workers:options.update(persistent_workers=True,prefetch_factor=4)
        loaders[split]=DataLoader(AlignedTrackingDataset(datasets[split],structure['identity_alignments'][split]),
            batch_size=settings['batch_size'],sampler=sampler if split=='train' else None,
            shuffle=False,collate_fn=trajectory_collate,**options)
    optimizer=build_optimizer(model.parameters(),cfg=config.TRAIN.optimizer)
    scheduler=build_scheduler(optimizer,cfg=config.TRAIN.scheduler)
    criterion=build_criterion(config.TRAIN.criterion)
    metadata={k:audit[k] for k in ('factory','model_variant','implementation_sha256','data_adapter_sha256','structure_report_sha256')}
    metadata['classes']=[datasets['train'].label_map[i] for i in range(10)]
    class ProjectTrainer(TrackingTrainerClassification):
        def _forward_batch(self,batch):
            moved={k:v.to(self.device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
            return self.model(moved),moved.get('labels')

        def _save_checkpoint(self,*args,**kwargs):
            path=Path(super()._save_checkpoint(*args,**kwargs))
            state=torch.load(path,map_location='cpu',weights_only=True);state['gar_model']=metadata
            temporary=path.with_suffix('.tmp');torch.save(state,temporary);temporary.replace(path)
            return str(path)
    selection=document['TRAIN']['selection'];save_dir=run/'checkpoints'
    trainer=ProjectTrainer(train_loader=loaders['train'],val_loader=loaders['valid'],test_loader=None,
        model=model,optimizer=optimizer,scheduler=scheduler,criterion=criterion,class_weights=None,
        class_names=datasets['train'].label_map,save_dir=str(save_dir),model_name=f"E12-{audit['model_variant']}",
        max_epochs=document['TRAIN']['epochs'],device=torch.device('cuda'),top_k=2,
        patience=selection['patience'],monitor=selection['monitor'],mode=selection['mode'],
        revert_on_lr_reduction=True,config=config)
    trainer.train(save_every=document['TRAIN']['checkpoint']['save_every'])
    checkpoint=Path(trainer.best_checkpoint_path)
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if state.get('gar_model')!=metadata:raise RuntimeError('Checkpoint factory metadata mismatch')
    reloaded=TrackingWithTrajectory(TrackingModel(config,torch.device('cuda')),audit['model_variant']).cuda()
    reloaded.load_state_dict(state['state_dict'],strict=True);reloaded.eval()
    predictions={'version':'2.0','task':'action_classification','metadata':{'type':'predictions'},'data':[]}
    with torch.inference_mode():
        for batch in loaders['valid']:
            moved={k:v.to('cuda') if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
            probs=reloaded(moved).softmax(dim=-1);confidence,indices=probs.max(dim=-1)
            for sid,label,conf in zip(batch['id'],indices.tolist(),confidence.tolist()):
                predictions['data'].append({'id':sid,'labels':{'action':{'label':metadata['classes'][label],'confidence':conf}}})
    replay=run/'validation-replay';replay.mkdir(exist_ok=False)
    (replay/'predictions_valid.json').write_text(json.dumps(predictions,indent=2))
    historical=checkpoint.parent.parent/str(state['epoch'])/f"predictions_valid_epoch_{state['epoch']}.json"
    report=compare_predictions(json.loads(Path(audit['valid']['path']).read_text()),json.loads(historical.read_text()),predictions)
    report.update({'experiment':audit['experiment'],'seed':audit['seed'],'checkpoint_epoch':state['epoch'],
                   'checkpoint_sha256':sha256(checkpoint),'gar_model':metadata,'test_data_read':False,
                   'runner_sha256':sha256(Path(__file__))})
    (replay/'replay-check.json').write_text(json.dumps(report,indent=2))
    if report['label_mismatches']:raise RuntimeError('Selected checkpoint does not replay its historical predictions')
    result={'checkpoint':str(checkpoint),'phase':audit['phase'],'factory':audit['factory'],
            'model_variant':audit['model_variant'],'validation_replay_passed':True,'test_inference_performed':False}
    (run/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
