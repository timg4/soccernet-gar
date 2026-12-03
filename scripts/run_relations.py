"""R01: pinned training loop, explicit routing adapter, strict replay, outer inference."""
from __future__ import annotations
import argparse
import gc
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_relation_run import FACTORY, validate_r01
from prepare_tracking_run import CLASSES, sha256
from check_relation_integration import common_state_hash
from replay_tracking_validation import compare_predictions
from analyze_tracking_run import evaluate, index_rows
from train_tracking import OSL_REVISION


def make_loader(dataset, config, split, routing, generator, training=False):
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from opensportslib.core.utils.seed import seed_worker
    from gar_models.relation_data import RelationDataset, relation_collate
    options = getattr(config.DATA.common.splits, split).dataloader
    workers = int(options.num_workers)
    wrapped = RelationDataset(dataset, routing)
    sampler = None
    if training:
        sampling = config.TRAIN.sampling
        if not sampling.use_weighted_sampler or sampling.use_weighted_loss:
            raise ValueError('Expected original sampler and unweighted loss')
        sampler = WeightedRandomSampler(wrapped.get_sample_weights(),
            int(sampling.samples_per_class) * wrapped.num_classes(), replacement=True, generator=generator)
    kwargs = dict(batch_size=int(options.batch_size), shuffle=False, sampler=sampler,
        num_workers=workers, pin_memory=bool(getattr(options, 'pin_memory', True)),
        worker_init_fn=seed_worker, generator=generator, drop_last=training,
        collate_fn=relation_collate, persistent_workers=workers > 0)
    if workers:
        kwargs['prefetch_factor'] = 4
    return DataLoader(wrapped, **kwargs)


def infer(config, manifest, routing, model, classes, device):
    import torch
    from opensportslib.datasets.builder import build_dataset
    dataset = build_dataset(config, str(manifest), None, split='test')
    loader = make_loader(dataset, config, 'valid', routing, torch.Generator().manual_seed(42))
    predictions = {'version': '2.0', 'task': 'action_classification',
        'metadata': {'type': 'predictions'}, 'data': []}
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            moved = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            confidence, labels = model(moved).softmax(-1).max(-1)
            for sid, label, conf in zip(batch['id'], labels.tolist(), confidence.tolist(), strict=True):
                predictions['data'].append({'id': sid, 'labels': {'action': {'label': classes[label], 'confidence': conf}}})
    if index_rows(predictions).keys() != index_rows(json.loads(manifest.read_text())).keys():
        raise ValueError('Incomplete inference IDs')
    return predictions


def run_all(run, osl_root):
    import torch
    import opensportslib
    from opensportslib.apis import ClassificationModel
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.models.base.tracking import TrackingModel
    from opensportslib.core.trainer.classification_trainer import TrackingTrainerClassification
    from opensportslib.core.optimizer.builder import build_optimizer
    from opensportslib.core.scheduler.builder import build_scheduler
    from opensportslib.core.loss.builder import build_criterion
    from opensportslib.core.utils.seed import set_reproducibility
    from gar_models.relations import TrackingWithRelations
    audit, plan = validate_r01(run)
    if (run / 'training-started.json').exists():
        raise ValueError('Never overwrite or silently restart a run')
    revision = subprocess.check_output(['git', '-C', str(osl_root), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(osl_root), 'status', '--porcelain', '--untracked-files=no'], text=True).strip()
    if revision != OSL_REVISION or dirty or not Path(opensportslib.__file__).resolve().is_relative_to(osl_root):
        raise ValueError('Expected clean pinned reference')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Exactly one allocated CUDA GPU required')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s', force=True)
    device = torch.device('cuda')
    set_reproducibility(42)
    config = ClassificationModel(config=str(run / 'config.yaml')).config
    routing = json.loads(Path(plan['routing_path']).read_text())['alignments']
    datasets = {role: build_dataset(config, audit[role]['path'], None, split=role) for role in ('train', 'valid')}
    classes = [datasets['train'].label_map[i] for i in range(10)]
    if set(classes) != CLASSES or datasets['train'].label_map != datasets['valid'].label_map:
        raise ValueError('Different class maps')
    model = TrackingWithRelations(TrackingModel(config, device), audit['variant']).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters != plan['parameters'][audit['variant']]:
        raise ValueError('Unexpected parameter count')
    common_hash = common_state_hash(model)
    if common_hash != plan['common_initial_state_sha256']:
        raise ValueError('Shared initialization differs from integration proof')
    metadata = {'factory': FACTORY, 'variant': audit['variant'], 'classes': classes,
        'plan_sha256': audit['plan_sha256'], 'routing_sha256': plan['routing_sha256'],
        'implementation_sha256': plan['implementation_sha256']}
    started = {'plan_sha256': audit['plan_sha256'], 'variant': audit['variant'], 'phase': audit['phase'],
        'fold': audit['fold'], 'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
        'common_initial_state_sha256': common_hash, 'parameters': parameters,
        'torch': torch.__version__, 'gpu': torch.cuda.get_device_properties(0).name,
        'training_loop': 'unmodified pinned TrackingTrainerClassification.train; only _forward_batch passes aligned input',
        'loader_recipe': 'original weighted sampler, generator, batch size, workers, prefetch, drop_last; routing collate only',
        'model_metadata': metadata}
    (run / 'training-started.json').write_text(json.dumps(started, indent=2))
    generator = torch.Generator().manual_seed(42)
    # Ordering matches the pinned dispatcher: optimizer/scheduler/loss before loaders.
    optimizer = build_optimizer(model.parameters(), cfg=config.TRAIN.optimizer)
    scheduler = build_scheduler(optimizer, cfg=config.TRAIN.scheduler)
    criterion = build_criterion(config.TRAIN.criterion)
    loaders = {role: make_loader(datasets[role], config, role, routing, generator, role == 'train')
               for role in ('train', 'valid')}

    class RelationTrainer(TrackingTrainerClassification):
        def _forward_batch(self, batch):
            moved = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            return self.model(moved), moved.get('labels')

    trainer = RelationTrainer(train_loader=loaders['train'], val_loader=loaders['valid'], test_loader=None,
        model=model, optimizer=optimizer, scheduler=scheduler, criterion=criterion, class_weights=None,
        class_names=datasets['train'].label_map, save_dir=str(run / 'checkpoints'), model_name='gar_relations',
        max_epochs=int(config.TRAIN.epochs), device=device, top_k=2,
        patience=int(config.TRAIN.selection.patience), monitor=config.TRAIN.selection.monitor,
        mode=config.TRAIN.selection.mode, revert_on_lr_reduction=True, config=config)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    trainer.train(save_every=int(config.TRAIN.checkpoint.save_every))
    torch.cuda.synchronize()
    training_seconds = time.monotonic() - start
    peak_memory = torch.cuda.max_memory_allocated()
    checkpoint = Path(trainer.best_checkpoint_path).resolve()
    if not checkpoint.is_relative_to(run):
        raise ValueError('Checkpoint leaves run')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if state.get('monitor') != 'balanced_accuracy' or not all(torch.isfinite(v).all() for v in state['state_dict'].values()):
        raise ValueError('Invalid selected model')
    state['gar_model'] = metadata
    temporary = checkpoint.with_suffix('.r01.tmp')
    torch.save(state, temporary)
    temporary.replace(checkpoint)
    checkpoint_hash = sha256(checkpoint)
    del trainer, loaders, datasets, model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    reloaded = TrackingWithRelations(TrackingModel(config, device), audit['variant']).to(device)
    reloaded.load_state_dict(state['state_dict'], strict=True)
    replayed = infer(config, Path(audit['valid']['path']), routing, reloaded, classes, device)
    replay_dir = run / 'validation-replay'
    replay_dir.mkdir(exist_ok=False)
    (replay_dir / 'predictions.json').write_text(json.dumps(replayed))
    historical = checkpoint.parent.parent / str(state['epoch']) / f"predictions_valid_epoch_{state['epoch']}.json"
    comparison = compare_predictions(json.loads(Path(audit['valid']['path']).read_text()),
        json.loads(historical.read_text()), replayed)
    replay = {'label_mismatches': comparison['label_mismatches'],
        'max_confidence_difference': comparison['max_confidence_difference'],
        'passed': comparison['label_mismatches'] == 0 and comparison['max_confidence_difference'] <= 1e-6,
        'checkpoint_sha256': checkpoint_hash, 'epoch': state['epoch'], 'plan_sha256': audit['plan_sha256']}
    if audit['phase'] == 'r01_full':
        replay['metrics'] = comparison['metrics']
    (replay_dir / 'replay-check.json').write_text(json.dumps(replay, indent=2))
    if not replay['passed']:
        raise ValueError('Selected checkpoint does not replay')
    assessment_dir = run / 'assessment'
    assessment_dir.mkdir(exist_ok=False)
    frozen = {'checkpoint': str(checkpoint), 'checkpoint_sha256': checkpoint_hash,
        'selected_using': 'inner selection games only', 'assessment_manifest_sha256': audit['assessment']['sha256'],
        'plan_sha256': audit['plan_sha256'], 'inner_replay_passed': True}
    (assessment_dir / 'frozen-checkpoint.json').write_text(json.dumps(frozen, indent=2))
    outer = infer(config, Path(audit['assessment']['path']), routing, reloaded, classes, device)
    (assessment_dir / 'predictions.json').write_text(json.dumps(outer))
    if sha256(checkpoint) != checkpoint_hash:
        raise ValueError('Checkpoint changed during inference')
    report = dict(frozen, phase=audit['phase'], fold=audit['fold'], variant=audit['variant'],
        protocol_sha256=audit['protocol_sha256'], official_validation_used=False, official_test_used=False)
    if audit['phase'] == 'r01_full':
        report['metrics'] = evaluate(json.loads(Path(audit['assessment']['path']).read_text()), outer)
    else:
        report['functional_assessment_ids_checked'] = len(outer['data'])
    (assessment_dir / 'report.json').write_text(json.dumps(report, indent=2))
    result = dict(complete=True, phase=audit['phase'], variant=audit['variant'], fold=audit['fold'],
        plan_sha256=audit['plan_sha256'], checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_hash,
        parameters=parameters, common_initial_state_sha256=common_hash, validation_replay_passed=True,
        label_mismatches=replay['label_mismatches'], max_confidence_difference=replay['max_confidence_difference'],
        assessment_completed_once=True, official_validation_used=False, official_test_used=False,
        training_seconds=training_seconds, peak_allocated_gpu_bytes=peak_memory)
    (run / 'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--osl-root', type=Path, required=True)
    a = p.parse_args()
    run_all(a.run_dir.resolve(), a.osl_root.resolve())
