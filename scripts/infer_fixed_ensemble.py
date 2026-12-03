"""CPU-only, frozen full-softmax replay for E02; no training or mixture scoring."""
import argparse
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_tracking_run import sha256
from gar_models.fixed_ensemble import canonical_probabilities


def checked_plan(path, expected):
    if sha256(path) != expected:
        raise ValueError('Changed frozen ensemble plan')
    plan = json.loads(path.read_text())
    if plan['weights'] != {'E01': .5, 'temporal': .5} or plan['training'] or plan['calibration'] or plan['learned_gate']:
        raise ValueError('Different ensemble experiment')
    for name, digest in plan['implementation_sha256'].items():
        if sha256(ROOT / name) != digest:
            raise ValueError('Changed implementation: ' + name)
    for key in ['source_manifest', 'routing_path', 'protocol_path', 'source_archive', 'r01_plan']:
        digest_key = {'source_manifest': 'source_manifest_sha256', 'routing_path': 'routing_sha256', 'protocol_path': 'protocol_sha256',
                      'source_archive': 'source_archive_sha256', 'r01_plan': 'r01_plan_sha256'}[key]
        if sha256(Path(plan[key])) != plan[digest_key]:
            raise ValueError('Changed source: ' + key)
    return plan


def collate(items):
    from scripts.infer_submission_e01 import blind_collate
    from gar_models.trajectory import align_trajectory_features
    result = blind_collate(items)
    if any('_trajectory_indices' in item for item in items):
        aligned = []
        for item in items:
            features = torch.stack([g.x for g in item['graphs']])
            mapping = item.get('_trajectory_indices')
            aligned.append(align_trajectory_features(features, mapping) if mapping is not None else features)
        padded = aligned[0].new_zeros((len(items), 16, max(x.shape[1] for x in aligned), 8))
        for i, features in enumerate(aligned):
            padded[i, :, :features.shape[1]] = features
        result['trajectory_x'] = padded
    return result


def execute(plan_path, expected_sha, fold, output, osl_root):
    import opensportslib
    from opensportslib.apis import ClassificationModel
    from opensportslib.models.base.tracking import TrackingModel
    from torch.utils.data import DataLoader
    from gar_models.relations import TrackingWithRelations
    from gar_models.relation_data import RelationDataset, relation_collate
    from gar_models.submission_tracking import LabelBlindTrackingDataset
    plan = checked_plan(plan_path, expected_sha)
    revision = subprocess.check_output(['git', '-C', str(osl_root), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(osl_root), 'status', '--porcelain', '--untracked-files=no'], text=True).strip()
    if revision != plan['osl_revision'] or dirty or not Path(opensportslib.__file__).resolve().is_relative_to(osl_root):
        raise ValueError('Expected clean pinned OpenSportsLib')
    torch.set_num_threads(plan['execution']['torch_threads']); torch.set_num_interop_threads(1)
    torch.manual_seed(plan['execution']['seed'])
    spec = plan['folds'][fold]
    split = spec['splits']['assessment']; manifest = Path(split['path'])
    if sha256(manifest) != split['sha256']:
        raise ValueError('Changed assessment source')
    source = json.loads(manifest.read_text())
    expected_ids = {r['id'] for r in source['data']}
    if len(expected_ids) != len(source['data']):
        raise ValueError('Duplicate source IDs')
    if output.exists():
        raise ValueError('Never overwrite a probability replay')
    output.mkdir(parents=True)
    blinded = {k: v for k, v in source.items() if k != 'data'}
    blinded['data'] = [{'id': r['id'], 'inputs': r['inputs']} for r in source['data']]
    blind_path = output / 'inputs.json'
    blind_path.write_text(json.dumps(blinded))
    configs, models = {}, {}
    for name, descriptor in spec['models'].items():
        for key in ['checkpoint', 'config', 'checkpoint_config', 'previous_predictions']:
            if sha256(Path(descriptor[key])) != descriptor[key + '_sha256']:
                raise ValueError('Changed frozen component: ' + key)
        document = yaml.safe_load(Path(descriptor['checkpoint_config']).read_text())
        config = ClassificationModel(config=descriptor['checkpoint_config']).config
        model = TrackingModel(config, torch.device('cpu'))
        if name == 'temporal':
            model = TrackingWithRelations(model, 'temporal')
        state = torch.load(descriptor['checkpoint'], map_location='cpu', weights_only=True)
        if state['monitor'] != 'balanced_accuracy' or state['mode'] != 'max':
            raise ValueError('Changed component selection')
        model.load_state_dict(state['state_dict'], strict=True)
        if sum(p.numel() for p in model.parameters()) != (180510 if name == 'E01' else 194750):
            raise ValueError('Different component architecture')
        if name == 'temporal' and (state['gar_model']['plan_sha256'] != plan['r01_plan_sha256'] or
                                   state['gar_model']['classes'] != descriptor['classes'] or
                                   state['gar_model']['variant'] != 'temporal'):
            raise ValueError('Changed temporal checkpoint metadata')
        if not all(torch.isfinite(t).all() for t in state['state_dict'].values()):
            raise ValueError('Nonfinite component weights')
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        models[name] = model; configs[name] = document
        del state
    if configs['E01']['DATA']['inputs'] != configs['temporal']['DATA']['inputs']:
        raise ValueError('Different component input recipes')
    document = deepcopy(configs['E01'])
    document['SYSTEM']['device'] = 'cpu'; document['SYSTEM']['gpu']['count'] = 0
    source_root = str(Path(plan['source_manifest']).parent)
    for role in ['train', 'valid', 'test']:
        document['DATA']['common']['splits'][role]['annotation_path'] = str(blind_path)
        document['DATA']['common']['splits'][role]['source_path'] = source_root
    config_path = output / 'inference.yaml'
    config_path.write_text(yaml.safe_dump(document, sort_keys=False))
    config = ClassificationModel(config=str(config_path)).config
    dataset = LabelBlindTrackingDataset(config, str(blind_path), split='test')
    if dataset.transforms:
        raise ValueError('Inference augmentation is forbidden')
    routing = json.loads(Path(plan['routing_path']).read_text())['alignments']
    wrapped = RelationDataset(dataset, routing)
    # Compare graph and aligned trajectory tensors with the frozen R01 collator.
    # Constant dummy labels enable that collator only; no true labels enter either model.
    indices = list(range(min(3, len(wrapped))))
    indices += [i for i, r in enumerate(blinded['data']) if r['id'] in routing][:2]
    items = [wrapped[i] for i in sorted(set(indices))]
    actual = collate(items)
    reference = relation_collate([dict(item, label=0) for item in items])
    for key in ['x', 'edge_index', 'batch', 'trajectory_x']:
        if (key in actual) != (key in reference) or (key in actual and not torch.equal(actual[key], reference[key])):
            raise ValueError('Inference collator changed original inputs: ' + key)
    (output / 'started.json').write_text(json.dumps(dict(plan_sha256=expected_sha, fold=fold,
        slurm_job_id=os.environ.get('SLURM_JOB_ID'), original_collator_inputs_equal=True,
        technical_ids=[item['id'] for item in items], cpu_only=True, training=False), indent=2))
    loader = DataLoader(wrapped, batch_size=plan['execution']['batch_size'], num_workers=plan['execution']['loader_workers'],
                        shuffle=False, drop_last=False, collate_fn=collate, persistent_workers=True,
                        prefetch_factor=2, generator=torch.Generator().manual_seed(42))
    blocks = {name: [] for name in models}; ids = []
    start = time.monotonic()
    with torch.inference_mode():
        for batch in loader:
            if 'labels' in batch:
                raise ValueError('True labels must not enter inference')
            ids.extend(batch['id'])
            for name, model in models.items():
                p = model(batch).softmax(-1).numpy()
                blocks[name].append(p)
    duration = time.monotonic() - start
    if len(ids) != len(set(ids)) or set(ids) != expected_ids:
        raise ValueError('Incomplete probability IDs')
    arrays = {}; replay = {}
    for name, descriptor in spec['models'].items():
        raw = np.concatenate(blocks[name])
        classes = descriptor['classes']
        arrays[name] = canonical_probabilities(raw, classes, plan['canonical_classes']).astype(np.float32)
        previous_rows = json.loads(Path(descriptor['previous_predictions']).read_text())['data']
        previous = {r['id']: r['labels']['action'] for r in previous_rows}
        if len(previous) != len(previous_rows) or set(previous) != expected_ids:
            raise ValueError('Incomplete historical component predictions')
        guesses = raw.argmax(1)
        mismatches = sum(classes[int(g)] != previous[sid]['label'] for sid, g in zip(ids, guesses))
        if any(plan['canonical_classes'][int(g)] != previous[sid]['label']
               for sid, g in zip(ids, arrays[name].argmax(1))):
            raise ValueError('Canonical class tie handling changes component replay')
        max_delta = max(abs(float(raw[i, g]) - previous[sid]['confidence']) for i, (sid, g) in enumerate(zip(ids, guesses)))
        if mismatches or max_delta > 1e-5 or sha256(Path(descriptor['checkpoint'])) != descriptor['checkpoint_sha256']:
            raise ValueError(f'Component replay failed: {name}, {mismatches} class differences, max confidence {max_delta}')
        replay[name] = dict(label_mismatches=mismatches, max_confidence_difference=max_delta,
                            checkpoint_sha256=descriptor['checkpoint_sha256'], strict_load=True)
    target = output / 'probabilities.npz'
    np.savez_compressed(target, ids=np.asarray(ids), classes=np.asarray(plan['canonical_classes']), **arrays)
    result = dict(complete=True, plan_sha256=expected_sha, fold=fold, samples=len(ids),
                  probabilities_sha256=sha256(target), replay=replay, cpu_inference_seconds=duration,
                  original_collator_inputs_equal=True, training=False, official_validation_used=False, official_test_used=False)
    (output / 'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    del models, loader, dataset; gc.collect()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True); p.add_argument('--plan-sha256', required=True)
    p.add_argument('--fold', type=int, choices=[0, 1, 2], required=True)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--osl-root', type=Path, required=True)
    a = p.parse_args()
    execute(a.plan.resolve(), a.plan_sha256, a.fold, a.output.resolve(), a.osl_root.resolve())
