"""Audit the published baseline on three known train inputs; never score test."""
import argparse
import json
from pathlib import Path
import sys

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_tracking_run import sha256
from infer_submission_e01 import blind_collate, configure, verify_environment
from gar_models.submission_tracking import LabelBlindTrackingDataset


def check(reference_dir, submission_dir, osl_root):
    from opensportslib.apis import ClassificationModel
    from opensportslib.models.base.tracking import TrackingModel
    torch.set_num_threads(1)
    if (reference_dir / 'technical-check.json').exists():
        raise ValueError('Never overwrite an inspected technical check')
    frozen = verify_environment(submission_dir, osl_root)
    source_path = Path('/data/fs201484/tg12829/sngar-data/snapshots/' + frozen['dataset_commit'] + '/train/train.json')
    source = json.loads(source_path.read_text())
    if source['hf_split'] != 'train':
        raise ValueError('Official train only')
    selected = {'train_053719', 'train_014627', 'train_006878'}
    rows = [{'id': r['id'], 'inputs': r['inputs']} for r in source['data'] if r['id'] in selected]
    if len(rows) != 3:
        raise ValueError('Missing fixed technical clips')
    tiny = reference_dir / 'known-train-inputs.json'
    tiny.write_text(json.dumps({'version': '2.0', 'task': 'action_classification',
        'labels': source['labels'], 'data': rows}))
    config_path = configure(submission_dir, frozen, tiny, source_path.parent, reference_dir / 'runtime')
    config = ClassificationModel(config=str(config_path)).config
    dataset = LabelBlindTrackingDataset(config, str(tiny), split='test')
    if dataset.transforms or [dataset.label_map[i] for i in range(10)] != frozen['classes']:
        raise ValueError('Changed labels or augmentations')
    items = [dataset[i] for i in range(len(dataset))]
    if any(item.get('label') is not None for item in items):
        raise ValueError('Technical inputs must be unlabeled')
    batch = blind_collate(items)
    metadata = json.loads((reference_dir / 'checkpoint-metadata.json').read_text())
    published_path = reference_dir / 'official-best_epoch_78.pt'
    if sha256(published_path) != metadata['checkpoint_sha256']:
        raise ValueError('Changed published checkpoint')
    published = torch.load(published_path, map_location='cpu', weights_only=True)
    own = torch.load(frozen['checkpoint'], map_location='cpu', weights_only=True)
    if set(published['state_dict']) != set(own['state_dict']):
        raise ValueError('Different model state keys')
    if any(published['state_dict'][k].shape != v.shape or published['state_dict'][k].dtype != v.dtype
           for k, v in own['state_dict'].items()):
        raise ValueError('Different model state shapes/dtypes')
    cases = []
    for name, state in [('published', published), ('E01', own)]:
        model = TrackingModel(config, torch.device('cpu')).eval()
        model.load_state_dict(state['state_dict'], strict=True)
        if not all(torch.isfinite(v).all() for v in model.state_dict().values()):
            raise ValueError('Nonfinite model state')
        with torch.inference_mode():
            logits = model(batch)
            if logits.shape != (3, 10) or not torch.isfinite(logits).all():
                raise ValueError('Invalid technical output')
        cases.append({'name': name, 'parameters': sum(p.numel() for p in model.parameters()),
            'epoch': state['epoch'], 'monitor': state['monitor'], 'mode': state['mode'],
            'scheduler_mode': state['scheduler'].get('mode'), 'strict_load_passed': True,
            'finite_output_shape': list(logits.shape)})
    if sha256(published_path) != metadata['checkpoint_sha256'] or sha256(Path(frozen['checkpoint'])) != frozen['checkpoint_sha256']:
        raise ValueError('Weights changed')
    expected = yaml.safe_load((ROOT / 'configs/upstream_tracking.yaml').read_text())
    ours = yaml.safe_load((Path(frozen['training_run']) / 'config.yaml').read_text())
    same_model = ours['MODEL'] == expected['MODEL']
    same_inputs = ours['DATA']['inputs'] == expected['DATA']['inputs']
    changes = {k: {'reference': expected['TRAIN'].get(k), 'E01': ours['TRAIN'].get(k)}
        for k in set(expected['TRAIN']) | set(ours['TRAIN']) if expected['TRAIN'].get(k) != ours['TRAIN'].get(k)}
    if not same_model or not same_inputs or set(changes) != {'selection'}:
        raise ValueError('More differences than the recorded E01 selection change')
    report = {'passed': True, 'scope': 'Checkpoint/config/forward compatibility only, no quality comparison',
        'models': cases, 'state_schema_identical': True, 'state_tensor_count': len(published['state_dict']),
        'canonical_model_config_identical': same_model, 'canonical_feature_config_identical': same_inputs,
        'training_recipe_differences': changes, 'known_train_clips': sorted(selected),
        'source_train_games': len({str(r['metadata']['game_id']) for r in source['data']}),
        'published_checkpoint_embeds_training_game_ids': False,
        'published_checkpoint_used_to_initialize_R01': False,
        'published_checkpoint_sha256': metadata['checkpoint_sha256'], 'own_checkpoint_sha256': frozen['checkpoint_sha256'],
        'checkpoint_source': metadata['source_url'], 'reference_revision': frozen['reference_revision'],
        'official_validation_read': False, 'test_inputs_or_labels_read': False,
        'training_or_optimizer_steps_performed': False, 'performance_metrics_computed': False,
        'published_test_score_reproduced': False, 'script_sha256': sha256(Path(__file__))}
    (reference_dir / 'technical-check.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('reference-dir', 'submission-dir', 'osl-root'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    check(a.reference_dir.resolve(), a.submission_dir.resolve(), a.osl_root.resolve())
