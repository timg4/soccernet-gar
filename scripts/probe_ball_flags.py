"""Fixed-weight CPU input diagnostic on the three already inspected Q03 clips."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gar_models.ball_quality import BallQualityDataset, BallQualityTrackingModel
from prepare_ball_quality_run import read_plan
from prepare_tracking_run import sha256
from train_tracking import OSL_REVISION


def probe(plan_path, probe_plan_path, ledger, clips_path, osl_root, output):
    import opensportslib
    from opensportslib.apis import ClassificationModel
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.models.base.tracking import TrackingModel
    from opensportslib.core.utils.data import tracking_collate_fn

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if output.exists():
        raise ValueError('Refusing to overwrite a diagnostic')
    revision = subprocess.check_output(['git', '-C', str(osl_root), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(osl_root), 'status', '--porcelain', '--untracked-files=no'], text=True).strip()
    if revision != OSL_REVISION or dirty or not Path(opensportslib.__file__).resolve().is_relative_to(osl_root):
        raise ValueError('Expected clean pinned reference')
    plan, _ = read_plan(plan_path)
    if sha256(plan_path) != '13baa2465763890b98de143c240d48919977026a84db8d7827f3319e33ed1d3d':
        raise ValueError('Changed frozen scientific plan')
    diagnostic_plan = json.loads(probe_plan_path.read_text())
    bundle = json.loads(clips_path.read_text())
    cases = bundle['clips']
    if [c['id'] for c in cases] != diagnostic_plan['cases'] or len(cases) != 3:
        raise ValueError('Changed diagnostic selection')
    if bundle['plan_sha256'] != sha256(plan_path):
        raise ValueError('Different inspection provenance')
    source_path = Path(plan['train_manifest_path'])
    if sha256(source_path) != plan['train_manifest_sha256']:
        raise ValueError('Changed official training source')
    source = json.loads(source_path.read_text())
    selected = set(diagnostic_plan['cases'])
    source['data'] = [r for r in source['data'] if r['id'] in selected]
    if {r['id'] for r in source['data']} != selected or len(source['data']) != 3:
        raise ValueError('Incomplete training cases')
    indexed = {r['id']: r for r in source['data']}
    for case in cases:
        row = indexed[case['id']]
        media = [i for i in row['inputs'] if i['type'] == 'tracking_parquet']
        if len(media) != 1 or media[0]['path'] != case['input_file']:
            raise ValueError('Changed media identity')
        path = (source_path.parent / media[0]['path']).resolve()
        if not path.is_relative_to(source_path.parent.resolve()) or sha256(path) != case['media_sha256']:
            raise ValueError('Changed native tracking')
    runs = {}
    for line in ledger.read_text().splitlines():
        run = Path(line)
        result = json.loads((run / 'result.json').read_text())
        if result['variant'] == 'real':
            if result['fold'] in runs:
                raise ValueError('Duplicate fold')
            runs[result['fold']] = (run, result)
    output.mkdir(parents=True)
    tiny = output / 'train-clips.json'
    tiny.write_text(json.dumps(source))
    results = []
    for fold in sorted({c['fold'] for c in cases}):
        run, provenance = runs[fold]
        checkpoint = Path(provenance['checkpoint'])
        if not provenance['complete'] or provenance['plan_sha256'] != sha256(plan_path):
            raise ValueError('Incomplete model')
        if sha256(checkpoint) != provenance['checkpoint_sha256']:
            raise ValueError('Changed selected weights')
        document = yaml.safe_load((run / 'config.yaml').read_text())
        document['SYSTEM']['device'] = 'cpu'
        document['SYSTEM']['gpu']['count'] = 0
        for key in ('log_dir', 'save_dir', 'work_dir'):
            document['SYSTEM']['paths'][key] = str(output / f'fold-{fold}' / key)
        for role in ('train', 'valid', 'test'):
            document['DATA']['common']['splits'][role]['source_path'] = str(source_path.parent)
            document['DATA']['common']['splits'][role]['annotation_path'] = str(tiny)
        document['DATA']['inputs']['tracking']['params']['preload_data'] = False
        config_path = output / f'cpu-fold-{fold}.yaml'
        config_path.write_text(yaml.safe_dump(document))
        config = ClassificationModel(config=str(config_path)).config
        dataset = build_dataset(config, str(tiny), None, split='test')
        samples = {item['id']: item for item in [dataset[i] for i in range(len(dataset))]}
        if samples.keys() != selected:
            raise ValueError('Unexpected diagnostic data')
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        metadata = state['gar_model']
        if metadata['variant'] != 'real' or metadata['plan_sha256'] != sha256(plan_path) or metadata['feature_order'] != 'VEMU':
            raise ValueError('Different checkpoint metadata')
        classes = metadata['classes']
        if len(classes) != 10 or [dataset.label_map[i] for i in range(10)] != classes:
            raise ValueError('Changed class ordering')
        model = BallQualityTrackingModel(TrackingModel(config, torch.device('cpu'))).eval()
        model.load_state_dict(state['state_dict'], strict=True)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        for case in [c for c in cases if c['fold'] == fold]:
            sid = case['id']
            trace = case['quality']['ball_trace']
            original = tracking_collate_fn([samples[sid]])
            batches, probabilities = {}, {}
            for variant in ('real', 'constant'):
                wrapped = BallQualityDataset([samples[sid]], {sid: trace}, variant)
                batch = tracking_collate_fn([wrapped[0]])
                if not torch.equal(batch['x'][:, :8], original['x']):
                    raise ValueError('Changed original eight features')
                for key in ('edge_index', 'batch'):
                    if not torch.equal(batch[key], original[key]):
                        raise ValueError('Changed graph structure')
                batches[variant] = batch
                with torch.inference_mode():
                    probabilities[variant] = model(batch).softmax(dim=-1)[0]
                if not torch.isfinite(probabilities[variant]).all():
                    raise ValueError('Nonfinite output')
            expected = case['predictions']['real']
            actual = probabilities['real']
            label = classes[actual.argmax().item()]
            difference = abs(actual.max().item() - expected['confidence'])
            if label != expected['label'] or difference > 1e-4:
                raise ValueError(f'Native reproduction failed: {sid}, {label}, {difference}')
            equal_input = torch.equal(batches['real']['x'], batches['constant']['x'])
            equal_output = torch.equal(probabilities['real'], probabilities['constant'])
            if sid == 'train_006878' and (not equal_input or not equal_output):
                raise ValueError('All-visible negative control failed')
            results.append({'id': sid, 'fold': fold, 'ball_trace': trace,
                'checkpoint_sha256': provenance['checkpoint_sha256'],
                'native_label_and_confidence_reproduced': True, 'native_confidence_difference': difference,
                'original_features_edges_and_batch_exact': True,
                'two_condition_inputs_identical': equal_input, 'two_condition_outputs_identical': equal_output,
                'conditions': {v: {'prediction': classes[p.argmax().item()], 'maximum_probability': p.max().item(),
                    'probabilities': dict(zip(classes, p.tolist(), strict=True))} for v, p in probabilities.items()}})
        if any(not torch.equal(value, before[key]) for key, value in model.state_dict().items()):
            raise ValueError('Model state changed during diagnostic')
        if sha256(checkpoint) != provenance['checkpoint_sha256']:
            raise ValueError('Checkpoint changed during diagnostic')
    results.sort(key=lambda r: diagnostic_plan['cases'].index(r['id']))
    report = {'complete': True, 'training_performed': False, 'device': 'cpu',
        'official_validation_used': False, 'official_test_used': False,
        'reference_revision': revision, 'torch': torch.__version__,
        'plan_sha256': sha256(plan_path), 'probe_plan_sha256': sha256(probe_plan_path),
        'script_sha256': sha256(Path(__file__)), 'inspection_clips_sha256': sha256(clips_path),
        'limits': diagnostic_plan['limits'], 'cases': results}
    (output / 'results.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({'complete': True, 'results': str(output / 'results.json'),
        'cases': [{k: r[k] for k in ('id', 'native_confidence_difference', 'conditions')} for r in results]}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'probe-plan', 'ledger', 'clips', 'osl-root', 'output-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    probe(args.plan.resolve(), args.probe_plan.resolve(), args.ledger.resolve(), args.clips.resolve(),
          args.osl_root.resolve(), args.output_dir.resolve())
