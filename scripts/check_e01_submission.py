"""Independent offline checks of the submission and provenance; never scores it."""
import hashlib
import json
import math
from pathlib import Path
import zipfile

import torch
import yaml


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


def check(root):
    reports = root / 'reports/SUBMISSION/E01-s42-r2'
    folder = root / 'runs/submissions/E01-s42-20261027-r2'
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    frozen = json.loads((reports / 'candidate-freeze.json').read_text())
    plan = json.loads((reports / 'inference-plan.json').read_text())
    native = json.loads((reports / 'submission-check.json').read_text())
    started = json.loads((reports / 'inference-started.json').read_text())
    stage = json.loads((reports / 'stage-complete.json').read_text())
    technical = json.loads((reports / 'check.json').read_text())
    expected = json.loads((folder / 'expected-ids.json').read_text())
    inputs = json.loads((folder / 'inputs.json').read_text())
    assert frozen['candidate'] == native['candidate'] == 'E01-s42-epoch65'
    assert native['complete'] and native['samples'] == len(expected) == len(set(expected)) == 13689
    assert not native['ground_truth_labels_read'] and not native['local_test_scoring_performed'] and not native['training_performed']
    assert stage['complete'] and not stage['ground_truth_columns_decoded'] and not stage['source_json_sidecars_read']
    assert stage['metadata_columns_decoded'] == ['sample_id', 'sample_index', 'shard_name']
    assert sha(reports / 'candidate-freeze.json') == plan['candidate_freeze_sha256']
    assert sha(reports / 'inference-plan.json') == started['inference_plan_sha256']
    assert sha(reports / 'inference-started.json') == native['inference_started_sha256']
    assert sha(reports / 'stage-complete.json') == plan['stage_sha256']
    assert sha(reports / 'check.json') == plan['technical_check_sha256']
    assert technical['passed'] and technical['original_graph_inputs_exact'] and technical['strict_checkpoint_load']
    expected_columns = ['videoTimeMs', 'frameNum', 'period', 'balls', 'homePlayers', 'awayPlayers']
    assert technical['projected_tracking_columns'] == started['tracking_columns_decoded'] == plan['tracking_columns_decoded'] == expected_columns
    assert technical['projection_preserves_reference_features_and_edges_exactly']
    assert not technical['test_inference_performed'] and not technical['training_performed']
    assert sha(folder / 'inference.yaml') == started['config_sha256']
    assert sha(folder / 'source-config.yaml') == plan['source_config_sha256'] == technical['source_config_sha256']
    original = yaml.safe_load((folder / 'source-config.yaml').read_text())
    actual = yaml.safe_load((folder / 'inference.yaml').read_text())
    for key in ['MODEL', 'TRAIN']:
        assert original[key] == actual[key]
    assert original['DATA']['inputs'] == actual['DATA']['inputs']
    assert actual['TRAIN']['selection']['monitor'] == 'balanced_accuracy' and actual['TRAIN']['selection']['mode'] == 'max'
    assert actual['SYSTEM']['device'] == 'cpu' and actual['SYSTEM']['gpu']['count'] == 0
    assert actual['DATA']['common']['classes'] == frozen['classes'] == started['classes']
    assert inputs['labels']['action']['labels'] == frozen['classes']
    assert {r['id'] for r in inputs['data']} == set(expected)
    assert all(set(r) == {'id', 'inputs'} and len(r['inputs']) == 1 and r['inputs'][0]['type'] == 'tracking_parquet' for r in inputs['data'])
    checkpoint = folder / 'best_epoch_65.pt'
    assert sha(checkpoint) == frozen['checkpoint_sha256'] == native['checkpoint_sha256'] == started['checkpoint_sha256'] == '24b2750803b49abe264a562661021bd168c5e2b261af1b48c7a80eb067aa3cc0'
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert state['epoch'] == 65 and state['monitor'] == 'balanced_accuracy' and state['mode'] == 'max'
    assert state['state_dict']['backbone.node_encoder.weight'].shape == (64, 8)
    assert all(torch.isfinite(v).all() for v in state['state_dict'].values())
    assert sha(reports / 'inference-source.zip') == plan['source_archive_sha256']
    with zipfile.ZipFile(reports / 'inference-source.zip') as archive:
        assert set(archive.namelist()) == set(plan['implementation_sha256'])
        for name, expected_hash in plan['implementation_sha256'].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == expected_hash
            assert sha(root / name) == expected_hash
    path = folder / 'submission-e01-s42-epoch65.zip'
    assert sha(path) == native['zip_sha256'] and path.stat().st_size == native['zip_bytes']
    with zipfile.ZipFile(path) as archive:
        assert archive.namelist() == ['predictions.json'] and archive.testzip() is None
        encoded = archive.read('predictions.json')
    assert hashlib.sha256(encoded).hexdigest() == native['predictions_sha256']
    doc = json.loads(encoded, object_pairs_hook=unique_pairs,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite JSON constant')))
    assert doc['version'] == '2.0' and doc['task'] == 'action_classification' and doc['metadata'] == {'type': 'predictions'}
    assert set(doc) == {'version', 'task', 'dataset_name', 'metadata', 'data'}
    rows = doc['data']
    assert len(rows) == len({r['id'] for r in rows}) == 13689
    assert {r['id'] for r in rows} == set(expected)
    classes = set(frozen['classes'])
    for row in rows:
        assert set(row) == {'id', 'labels'} and set(row['labels']) == {'action'}
        action = row['labels']['action']
        assert set(action) == {'label', 'confidence'} and action['label'] in classes
        assert isinstance(action['confidence'], float) and math.isfinite(action['confidence']) and 0 <= action['confidence'] <= 1
    report = {'passed': True, 'samples': 13689, 'archive_has_one_root_predictions_json': True,
        'expected_ids_exact_and_unique': True, 'all_class_names_and_confidences_valid': True,
        'checkpoint_source_and_runtime_config_verified': True, 'source_archive_and_code_verified': True,
        'native_label_blind_stage_verified': True, 'test_ground_truth_used': False,
        'event_annotation_columns_excluded_from_reader': True,
        'local_test_scoring_performed': False, 'zip_sha256': sha(path),
        'inference_plan_sha256': sha(reports / 'inference-plan.json')}
    (reports / 'independent-check.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    check(Path(__file__).resolve().parents[1])
