"""Frozen E01 test inference; no ground-truth reader, scorer or optimization."""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_tracking_run import CLASSES, sha256

REVISION = 'b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68'


def blind_collate(items):
    if any(item.get('label') is not None or 'labels' in item for item in items):
        raise ValueError('Only genuinely unlabeled items may enter inference')
    if not items or any(item['seq_len'] != 16 or len(item['graphs']) != 16 for item in items):
        raise ValueError('Expected sixteen original frames')
    from torch_geometric.data import Batch
    graphs = Batch.from_data_list([graph for item in items for graph in item['graphs']])
    return {'x': graphs.x, 'edge_index': graphs.edge_index, 'batch': graphs.batch,
        'batch_size': len(items), 'seq_len': 16, 'id': [item['id'] for item in items]}


def verify_environment(run, osl_root):
    import opensportslib
    frozen = json.loads((run / 'candidate-freeze.json').read_text())
    if frozen['candidate'] != 'E01-s42-epoch65' or frozen['checkpoint_sha256'] != '24b2750803b49abe264a562661021bd168c5e2b261af1b48c7a80eb067aa3cc0':
        raise ValueError('Different selected candidate')
    if sha256(Path(frozen['checkpoint'])) != frozen['checkpoint_sha256'] or set(frozen['classes']) != CLASSES:
        raise ValueError('Changed weights/classes')
    revision = subprocess.check_output(['git', '-C', str(osl_root), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(osl_root), 'status', '--porcelain', '--untracked-files=no'], text=True).strip()
    if revision != REVISION or dirty or not Path(opensportslib.__file__).resolve().is_relative_to(osl_root):
        raise ValueError('Expected clean pinned reference')
    return frozen


def configure(run, frozen, manifest, media_root, output, device='cpu'):
    original = Path(frozen['training_run']) / 'config.yaml'
    document = yaml.safe_load(original.read_text())
    expected = deepcopy(document)
    document['SYSTEM']['device'] = device
    document['SYSTEM']['gpu']['count'] = 0 if device == 'cpu' else 1
    for key in ('log_dir', 'save_dir', 'work_dir'):
        document['SYSTEM']['paths'][key] = str(output / key)
    document['DATA']['common']['data_root'] = str(media_root)
    document['DATA']['common']['classes'] = frozen['classes']
    for role in ('train', 'valid', 'test'):
        document['DATA']['common']['splits'][role]['source_path'] = str(media_root)
        document['DATA']['common']['splits'][role]['annotation_path'] = str(manifest)
    if any(document[key] != expected[key] for key in ('MODEL', 'TRAIN')) or document['DATA']['inputs'] != expected['DATA']['inputs']:
        raise ValueError('Unexpected model or feature recipe change')
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'inference.yaml'
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return path


def load_model(config, frozen):
    from opensportslib.models.base.tracking import TrackingModel
    state = torch.load(frozen['checkpoint'], map_location='cpu', weights_only=True)
    if state['epoch'] != 65 or state['monitor'] != 'balanced_accuracy' or state['mode'] != 'max':
        raise ValueError('Different selected checkpoint')
    if not all(torch.isfinite(v).all() for v in state['state_dict'].values()):
        raise ValueError('Nonfinite model state')
    model = TrackingModel(config, torch.device('cpu')).eval()
    model.load_state_dict(state['state_dict'], strict=True)
    return model


def profile(run, osl_root):
    from opensportslib.apis import ClassificationModel
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.core.utils.data import tracking_collate_fn
    from gar_models.submission_tracking import LabelBlindTrackingDataset
    from gar_models.submission_io import TRACKING_COLUMNS
    frozen = verify_environment(run, osl_root)
    output = run / 'technical-check'
    if (output / 'check.json').exists():
        raise ValueError('Technical check already recorded')
    output.mkdir(exist_ok=True)
    source_path = Path('/data/fs201484/tg12829/sngar-data/snapshots/' + frozen['dataset_commit'] + '/train/train.json')
    source = json.loads(source_path.read_text())
    selected = {'train_053719', 'train_014627', 'train_006878'}
    # Only three already inspected training inputs; no source labels copied.
    rows = [{'id': r['id'], 'inputs': r['inputs']} for r in source['data'] if r['id'] in selected]
    if len(rows) != 3:
        raise ValueError('Missing technical training clips')
    manifest = output / 'unlabeled-train-inputs.json'
    manifest.write_text(json.dumps({'version': '2.0', 'task': 'action_classification',
        'labels': source['labels'], 'data': rows}))
    cfg = configure(run, frozen, manifest, source_path.parent, output)
    config = ClassificationModel(config=str(cfg)).config
    dataset = LabelBlindTrackingDataset(config, str(manifest), split='test')
    if dataset.transforms or [dataset.label_map[i] for i in range(10)] != frozen['classes']:
        raise ValueError('Augmentations/class order changed')
    items = [dataset[i] for i in range(len(dataset))]
    if any(item.get('label') is not None for item in items):
        raise ValueError('Unexpected labels in technical unlabeled reader')
    batch = blind_collate(items)
    original_dataset = build_dataset(config, str(manifest), None, split='test')
    original_items = [original_dataset[i] for i in range(len(original_dataset))]
    # A discarded constant tensor lets the old collator serve as an exact graph
    # reference. It is never a true label, model input or scoring target.
    reference = tracking_collate_fn([dict(item, label=0) for item in original_items])
    for key in ('x', 'edge_index', 'batch'):
        if not torch.equal(batch[key], reference[key]):
            raise ValueError('Unlabeled collator changed graph inputs')
    model = load_model(config, frozen)
    repeated = blind_collate([items[i % 3] for i in range(32)])
    checks, first = [], None
    with torch.inference_mode():
        for threads in (1, 4):
            torch.set_num_threads(threads)
            for _ in range(2):
                actual = model(repeated)
            started = time.monotonic()
            for _ in range(3):
                actual = model(repeated)
            elapsed = (time.monotonic() - started) / 3
            if not torch.isfinite(actual).all() or actual.shape != (32, 10):
                raise ValueError('Invalid output shape/value')
            if first is None:
                first = actual.clone()
            else:
                torch.testing.assert_close(actual, first, atol=1e-5, rtol=1e-5)
                if not torch.equal(actual.argmax(-1), first.argmax(-1)):
                    raise ValueError('Threading changed technical decisions')
            checks.append({'threads': threads, 'seconds_per_batch32': elapsed})
    if sha256(Path(frozen['checkpoint'])) != frozen['checkpoint_sha256']:
        raise ValueError('Weights changed')
    report = {'passed': True, 'clips': sorted(selected), 'original_graph_inputs_exact': True,
        'strict_checkpoint_load': True, 'test_inference_performed': False, 'training_performed': False,
        'ground_truth_read': False, 'cpu_timing': checks,
        'recommended_threads': 4, 'execution_threads_fixed_to_original_pass': True,
        'projected_tracking_columns': TRACKING_COLUMNS,
        'projection_preserves_reference_features_and_edges_exactly': True,
        'script_sha256': sha256(Path(__file__)), 'checkpoint_sha256': frozen['checkpoint_sha256'],
        'source_config_sha256': sha256(Path(frozen['training_run']) / 'config.yaml')}
    (output / 'check.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


def package(document, expected_ids, output, expected_count=13689):
    if output.exists():
        raise ValueError('Never overwrite an existing submission')
    if document.get('version') != '2.0' or document.get('task') != 'action_classification':
        raise ValueError('Incorrect OSL prediction schema')
    if set(document) - {'version', 'task', 'dataset_name', 'metadata', 'data'}:
        raise ValueError('Unexpected top-level submission fields')
    rows = document.get('data', [])
    ids = [r['id'] for r in rows]
    if len(ids) != expected_count or len(set(ids)) != len(ids) or set(ids) != set(expected_ids) or len(expected_ids) != expected_count:
        raise ValueError('Missing/duplicate/unexpected prediction IDs')
    for row in rows:
        action = row['labels']['action']
        if set(row['labels']) != {'action'} or set(action) != {'label', 'confidence'}:
            raise ValueError('Unexpected prediction fields')
        if action['label'] not in CLASSES:
            raise ValueError('Unknown class')
        if not 0 <= action.get('confidence', -1) <= 1:
            raise ValueError('Invalid or nonfinite confidence')
        if set(row) != {'id', 'labels'}:
            raise ValueError('Only predictions and IDs may enter submission')
    encoded = json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
    with zipfile.ZipFile(output, 'x', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('predictions.json', encoded)
    with zipfile.ZipFile(output) as archive:
        if archive.namelist() != ['predictions.json'] or archive.read('predictions.json') != encoded or archive.testzip() is not None:
            raise ValueError('Incorrect submission archive')
    return {'samples': len(ids), 'zip_sha256': sha256(output), 'zip_bytes': output.stat().st_size,
        'predictions_sha256': hashlib.sha256(encoded).hexdigest()}


def infer(run, osl_root):
    from opensportslib.apis import ClassificationModel
    from gar_models.submission_tracking import LabelBlindTrackingDataset
    from gar_models.submission_io import TRACKING_COLUMNS
    from torch.utils.data import DataLoader
    frozen = verify_environment(run, osl_root)
    proof = json.loads((run / 'technical-check/check.json').read_text())
    if not proof['passed'] or proof['script_sha256'] != sha256(Path(__file__)):
        raise ValueError('Changed unverified inference program')
    if proof['projected_tracking_columns'] != TRACKING_COLUMNS or not proof['projection_preserves_reference_features_and_edges_exactly']:
        raise ValueError('Projection not verified against original feature pipeline')
    plan_path = run / 'inference-plan.json'
    plan = json.loads(plan_path.read_text())
    if (plan['candidate_freeze_sha256'] != sha256(run / 'candidate-freeze.json')
        or plan['technical_check_sha256'] != sha256(run / 'technical-check/check.json')
        or plan['source_config_sha256'] != proof['source_config_sha256']
        or sha256(Path(frozen['training_run']) / 'config.yaml') != plan['source_config_sha256']
        or plan['execution'] != {'device': 'cpu', 'threads': proof['recommended_threads'], 'batch_size': 32, 'workers': 4}):
        raise ValueError('Changed frozen inference plan/configuration')
    for name, expected in plan['implementation_sha256'].items():
        if sha256(ROOT / name) != expected:
            raise ValueError('Frozen inference code changed: ' + name)
    if (run / 'inference-started.json').exists():
        raise ValueError('Never silently repeat or restart test inference')
    stage_path = run / 'blind-test/stage-complete.json'
    stage = json.loads(stage_path.read_text())
    if sha256(stage_path) != plan['stage_sha256']:
        raise ValueError('Changed frozen media stage')
    if not stage['complete'] or stage['ground_truth_columns_decoded'] or stage['source_json_sidecars_read']:
        raise ValueError('Not an approved label-blind stage')
    for name, expected in stage['files_sha256'].items():
        if sha256(stage_path.parent / name) != expected:
            raise ValueError('Changed unlabeled test inputs')
    expected_ids = json.loads((stage_path.parent / 'expected-ids.json').read_text())
    output = run / 'inference'
    config_path = configure(run, frozen, stage_path.parent / 'inputs.json', stage_path.parent, output)
    config = ClassificationModel(config=str(config_path)).config
    torch.set_num_threads(int(proof['recommended_threads']))
    torch.set_num_interop_threads(1)
    dataset = LabelBlindTrackingDataset(config, str(stage_path.parent / 'inputs.json'), split='test')
    if len(dataset) != frozen['expected_test_clips'] or [dataset.label_map[i] for i in range(10)] != frozen['classes'] or dataset.transforms:
        raise ValueError('Unexpected data size/class order or augmentations')
    if any(s.get('label') is not None for s in dataset.samples):
        raise ValueError('True labels are forbidden in inference data')
    # Check all staged media bytes without looking at feature values or labels.
    media_proofs = json.loads((stage_path.parent / 'media-proof.json').read_text())
    if len(media_proofs) != len(expected_ids) or {r['id'] for r in media_proofs} != set(expected_ids):
        raise ValueError('Incomplete media proofs')
    for row in media_proofs:
        if sha256(stage_path.parent / row['path']) != row['sha256']:
            raise ValueError('Media bytes changed')
    model = load_model(config, frozen)
    started = {'candidate_freeze_sha256': sha256(run / 'candidate-freeze.json'),
        'inference_plan_sha256': sha256(plan_path),
        'checkpoint_sha256': frozen['checkpoint_sha256'], 'classes': frozen['classes'],
        'reference_revision': REVISION, 'script_sha256': sha256(Path(__file__)),
        'config_sha256': sha256(config_path), 'stage_sha256': sha256(stage_path),
        'device': 'cpu', 'threads': proof['recommended_threads'], 'batch_size': 32, 'workers': 4,
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'torch': torch.__version__,
        'tracking_columns_decoded': TRACKING_COLUMNS,
        'training_performed': False, 'ground_truth_labels_read': False, 'local_test_scoring_performed': False}
    with (run / 'inference-started.json').open('x') as stream:
        json.dump(started, stream, indent=2)
    loader = DataLoader(dataset, batch_size=32, num_workers=4, shuffle=False,
        drop_last=False, collate_fn=blind_collate, persistent_workers=True, prefetch_factor=2,
        generator=torch.Generator().manual_seed(42))
    rows, began = [], time.monotonic()
    with torch.inference_mode():
        for batch in loader:
            probabilities = model(batch).softmax(-1)
            if not torch.isfinite(probabilities).all():
                raise ValueError('Nonfinite class probabilities')
            confidence, indices = probabilities.max(-1)
            for sid, index, conf in zip(batch['id'], indices.tolist(), confidence.tolist(), strict=True):
                rows.append({'id': sid, 'labels': {'action': {'label': frozen['classes'][index], 'confidence': conf}}})
            if len(rows) % 1024 == 0:
                print(f'Predicted {len(rows)}/{len(dataset)} unlabeled inputs; elapsed {time.monotonic()-began:.1f}s', flush=True)
    document = {'version': '2.0', 'task': 'action_classification',
        'dataset_name': 'soccernet_gar_2027_predictions', 'metadata': {'type': 'predictions'}, 'data': rows}
    if sha256(Path(frozen['checkpoint'])) != frozen['checkpoint_sha256']:
        raise ValueError('Weights changed during inference')
    archive = run / 'submission-e01-s42-epoch65.zip'
    packaged = package(document, expected_ids, archive)
    report = dict(packaged, complete=True, candidate=frozen['candidate'], checkpoint_sha256=frozen['checkpoint_sha256'],
        inference_started_sha256=sha256(run / 'inference-started.json'),
        elapsed_seconds=time.monotonic()-began, archive=str(archive),
        ground_truth_labels_read=False, local_test_scoring_performed=False, training_performed=False)
    (run / 'submission-check.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--osl-root', type=Path, required=True)
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    (profile if args.profile else infer)(args.run_dir.resolve(), args.osl_root.resolve())
