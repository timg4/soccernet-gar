"""Independent local R01 hashes, split isolation, checkpoint, replay, metrics and bootstrap audit."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'runs/r01-results-20261029'
PLAN_SHA = 'c7780151a31a5833fdaa753df652b8d76cfd05b21dc504806b2dd82350fdb836'
VARIANTS = ['E01', 'pointwise', 'temporal']


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def index(document):
    result = {r['id']: r for r in document['data']}
    assert len(result) == len(document['data']), 'Duplicate IDs'
    return result


def main():
    torch.set_num_threads(1)
    plan = read(FOLDER / 'plan.json')
    assert sha(FOLDER / 'plan.json') == PLAN_SHA == sha(ROOT / 'reports/RELATIONEN/plan-2026-10-27-r3.json')
    archive = ROOT / 'reports/RELATIONEN/plan-2026-10-27-r3.source.zip'
    assert sha(archive) == plan['source_archive_sha256']
    with zipfile.ZipFile(archive) as z:
        for name, expected in plan['implementation_sha256'].items():
            assert hashlib.sha256(z.read(name)).hexdigest() == sha(ROOT / name) == expected, name
    export = read(FOLDER / 'export-manifest.json')
    assert export['complete'] and export['plan_sha256'] == PLAN_SHA
    assert sha(FOLDER / 'r01-native-results.tar.gz') == export['archive_sha256']
    for name, expected in export['files'].items():
        assert sha(FOLDER / name) == expected, name
    assert sha(FOLDER / 'source-train.json') == plan['train_manifest_sha256']
    assert sha(FOLDER / 'protocol.json') == plan['grouped_protocol_sha256']
    source = index(read(FOLDER / 'source-train.json'))
    protocol = read(FOLDER / 'protocol.json')
    summary = read(FOLDER / 'summary.json')
    assert summary['complete'] and summary['plan_sha256'] == PLAN_SHA
    assert not summary['official_validation_used'] and not summary['official_test_used']
    labels = sorted({r['labels']['action']['label'] for r in source.values()})
    assert len(source) == 62159 and len(labels) == 10
    games = sorted({str(r['metadata']['game_id']) for r in source.values()})
    assert len(games) == 45
    pooled = {v: {} for v in VARIANTS}
    replay_proof = []
    split_proof = []
    metric_proof = {}

    def metrics(truth, predictions, expected):
        ids = sorted(truth)
        assert set(ids) == set(predictions)
        y = [truth[s]['labels']['action']['label'] for s in ids]
        p = [predictions[s]['labels']['action']['label'] for s in ids]
        assert set(p) <= set(labels)
        values = dict(balanced_accuracy=balanced_accuracy_score(y, p),
                      accuracy=accuracy_score(y, p), macro_f1=f1_score(y, p, labels=labels, average='macro'))
        for key, value in values.items():
            assert abs(value - expected[key]) < 1e-12, key
        cm = confusion_matrix(y, p, labels=labels)
        assert cm.tolist() == expected['confusion_matrix']
        assert expected['samples'] == len(ids) and expected['classes'] == labels
        for i, row in enumerate(expected['per_class']):
            support, predicted, correct = int(cm[i].sum()), int(cm[:, i].sum()), int(cm[i, i])
            assert row['label'] == labels[i] and row['support'] == support > 0
            assert row['correct'] == correct and row['predicted'] == predicted
            assert abs(row['recall'] - correct / support) < 1e-12
            assert abs(row['precision'] - (correct / predicted if predicted else 0)) < 1e-12
            assert abs(row['f1'] - 2 * correct / (support + predicted)) < 1e-12
        actual_games = {}
        for sid in ids:
            game = str(truth[sid]['metadata']['game_id'])
            counts = actual_games.setdefault(game, dict(samples=0, correct=0))
            counts['samples'] += 1
            counts['correct'] += int(truth[sid]['labels']['action']['label'] == predictions[sid]['labels']['action']['label'])
        assert actual_games == expected['per_game_counts']
        return values

    for fold in range(3):
        manifests = {r: FOLDER / f'fold-{fold}/manifests/{r}.json' for r in ['train', 'valid', 'assessment']}
        rows = {r: index(read(p)) for r, p in manifests.items()}
        group = {r: {str(row['metadata']['game_id']) for row in d.values()} for r, d in rows.items()}
        assert [len(group[r]) for r in manifests] == [24, 6, 15]
        assert not group['train'] & group['valid'] and not group['train'] & group['assessment'] and not group['valid'] & group['assessment']
        assert set().union(*group.values()) == set(games)
        for role in manifests:
            entry = protocol['folds'][fold]['splits'][role]
            assert sha(manifests[role]) == entry['sha256']
            assert set(rows[role]) == {sid for sid, r in source.items() if str(r['metadata']['game_id']) in group[role]}
            assert len(rows[role]) == entry['count'] and group[role] == set(entry['game_ids'])
            assert dict(Counter(r['labels']['action']['label'] for r in rows[role].values())) == entry['class_counts']
            for sid, row in rows[role].items():
                assert row['labels'] == source[sid]['labels'] and row['metadata']['game_id'] == source[sid]['metadata']['game_id']
        split_proof.append(dict(fold=fold, game_counts={r: len(g) for r, g in group.items()},
                                clip_counts={r: len(d) for r, d in rows.items()}, disjoint=True))
        for variant in VARIANTS:
            path = FOLDER / f'fold-{fold}-{variant}'
            audit = read(path / 'manifest-audit.json')
            report = read(path / 'assessment/report.json')
            config = yaml.safe_load((path / 'config.yaml').read_text())
            assert config['DATA']['common']['splits']['test'] == config['DATA']['common']['splits']['valid']
            assert audit['assessment']['path'] not in (path / 'config.yaml').read_text()
            assert config['TRAIN'] == plan['training_recipe']
            for role in manifests:
                assert sha(manifests[role]) == audit[role]['sha256']
            assert report['inner_replay_passed'] and report['protocol_sha256'] == plan['grouped_protocol_sha256']
            assert not report['official_validation_used'] and not report['official_test_used']
            pred = index(read(path / 'assessment/predictions.json'))
            assert not pred.keys() & pooled[variant].keys()
            fold_metrics = metrics(rows['assessment'], pred, report['metrics'])
            native_fold = next(r for r in summary['folds'] if r['fold'] == fold and r['variant'] == variant)
            assert report['metrics'] == native_fold['metrics']
            pooled[variant].update(pred)
            replay = read(path / 'validation-replay/replay-check.json')
            assert replay['label_mismatches'] == 0 and replay['max_confidence_difference'] <= 1e-6
            assert replay['labels_match_historical_epoch'] if variant == 'E01' else replay['passed']
            assert replay['checkpoint_sha256'] == report['checkpoint_sha256']
            metric_proof[f'{fold}-{variant}'] = fold_metrics
            if variant == 'E01':
                assert replay['checkpoint_monitor'] == 'balanced_accuracy'
                assert replay['validation_manifest_sha256'] == sha(manifests['valid'])
                baseline = next(b for b in plan['baseline_E01'] if b['fold'] == fold)
                for remote, expected in baseline['files_sha256'].items():
                    local = path / remote.removeprefix(baseline['run_dir'] + '/')
                    assert sha(local) == expected
                continue
            result = read(path / 'result.json')
            started = read(path / 'training-started.json')
            frozen = read(path / 'assessment/frozen-checkpoint.json')
            state = torch.load(path / 'selected-checkpoint.pt', map_location='cpu', weights_only=True)
            assert result['complete'] and result['phase'] == audit['phase'] == 'r01_full'
            assert result['fold'] == audit['fold'] == fold and result['variant'] == audit['variant'] == variant
            assert result['plan_sha256'] == audit['plan_sha256'] == started['plan_sha256'] == frozen['plan_sha256'] == PLAN_SHA
            assert result['parameters'] == plan['parameters'][variant]
            assert result['common_initial_state_sha256'] == started['common_initial_state_sha256'] == plan['common_initial_state_sha256']
            assert audit['config_sha256'] == sha(path / 'config.yaml')
            assert audit['implementation_sha256'] == plan['implementation_sha256']
            assert not result['official_validation_used'] and not result['official_test_used'] and result['assessment_completed_once']
            checkpoint_sha = sha(path / 'selected-checkpoint.pt')
            assert checkpoint_sha == result['checkpoint_sha256'] == report['checkpoint_sha256'] == frozen['checkpoint_sha256']
            assert frozen['assessment_manifest_sha256'] == sha(manifests['assessment'])
            metadata = state['gar_model']
            assert metadata == started['model_metadata']
            assert metadata['factory'] == 'gar_models.relations.TrackingWithRelations' and metadata['variant'] == variant
            assert metadata['plan_sha256'] == PLAN_SHA and metadata['routing_sha256'] == plan['routing_sha256']
            assert metadata['implementation_sha256'] == plan['implementation_sha256'] and set(metadata['classes']) == set(labels)
            assert state['monitor'] == 'balanced_accuracy' and state['mode'] == 'max'
            assert all(torch.isfinite(t).all().item() for t in state['state_dict'].values())
            historical = index(read(path / 'selected-epoch-predictions.json'))
            repeated = index(read(path / 'validation-replay/predictions.json'))
            assert set(historical) == set(repeated) == set(rows['valid'])
            mismatches = sum(historical[s]['labels']['action']['label'] != repeated[s]['labels']['action']['label'] for s in repeated)
            delta = max(abs(historical[s]['labels']['action']['confidence'] - repeated[s]['labels']['action']['confidence']) for s in repeated)
            assert mismatches == replay['label_mismatches'] == 0 and delta == replay['max_confidence_difference'] <= 1e-6
            assert replay['epoch'] == state['epoch'] and replay['plan_sha256'] == PLAN_SHA
            metrics(rows['valid'], repeated, replay['metrics'])
            replay_proof.append(dict(fold=fold, variant=variant, epoch=state['epoch'],
                                     clips=len(repeated), mismatches=mismatches, max_confidence_difference=delta,
                                     checkpoint_sha256=checkpoint_sha))

    pooled_metrics = {v: metrics(source, p, summary['pooled_oof_metrics'][v]) for v, p in pooled.items()}
    gi = {g: i for i, g in enumerate(games)}
    ci = {c: i for i, c in enumerate(labels)}
    support = np.zeros((45, 10), dtype=np.int64)
    correct = {v: np.zeros_like(support) for v in VARIANTS}
    for sid, row in source.items():
        g, c = gi[str(row['metadata']['game_id'])], ci[row['labels']['action']['label']]
        support[g, c] += 1
        for v in VARIANTS:
            correct[v][g, c] += int(pooled[v][sid]['labels']['action']['label'] == row['labels']['action']['label'])
    rng = np.random.default_rng(plan['bootstrap']['seed'])
    draws = rng.integers(45, size=(plan['bootstrap']['repeats'], 45))
    weights = np.stack([np.bincount(d, minlength=45) for d in draws])
    denominators = weights @ support
    complete = (denominators > 0).all(axis=1)
    independent_comparisons = {}
    for first, second in [('pointwise', 'temporal'), ('E01', 'temporal'), ('E01', 'pointwise')]:
        expected = summary['comparisons'][second + '_minus_' + first]
        values = 100 * ((weights[complete] @ (correct[second] - correct[first])) / denominators[complete]).mean(axis=1)
        interval = np.quantile(values, [.025, .975]).tolist()
        assert np.allclose(interval, expected['game_cluster_bootstrap']['gain_pp_percentile_95_interval'], atol=1e-12, rtol=0)
        assert int((~complete).sum()) == expected['game_cluster_bootstrap']['incomplete_class_repeats'] == 0
        gain = 100 * (pooled_metrics[second]['balanced_accuracy'] - pooled_metrics[first]['balanced_accuracy'])
        folds = [100 * (metric_proof[f'{f}-{second}']['balanced_accuracy'] - metric_proof[f'{f}-{first}']['balanced_accuracy']) for f in range(3)]
        assert abs(gain - expected['gain_pp']) < 1e-12 and np.allclose(folds, expected['fold_gains_pp'], atol=1e-12, rtol=0)
        directional = gain > 0 and sum(g > 0 for g in folds) >= 2
        strict = directional and interval[0] > 0
        assert directional == expected['directional_criterion_met'] and strict == expected['strict_criterion_met']
        independent_comparisons[second + '_minus_' + first] = dict(gain_pp=gain, fold_gains_pp=folds,
                                                                  interval=interval, directional=directional, strict=strict)
    assert summary['predeclared_criterion_met'] == (independent_comparisons['temporal_minus_pointwise']['strict'] and independent_comparisons['temporal_minus_E01']['directional'])
    # Selection is recomputed from all eligible TRAIN clips before opening any scene.
    qplan = read(ROOT / 'reports/BALLFLAGS/plan-2026-10-26-r2.json')
    quality_path = ROOT / 'runs/quality-1881788/quality-by-clip.jsonl.gz'
    assert sha(quality_path) == qplan['quality_file_sha256']
    with gzip.open(quality_path, 'rt') as f:
        quality = {r['id']: r for r in map(json.loads, f)}
    inspection = read(FOLDER / 'inspection-clips.json')
    selection = []
    for category in ['gain', 'harm', 'control']:
        candidates = []
        for sid, row in source.items():
            label = row['labels']['action']['label']
            if label not in ['PASS', 'PLAYER SUCCESSFUL TACKLE'] or quality[sid]['ball_missing'] != 0:
                continue
            a = pooled['pointwise'][sid]['labels']['action']['label'] == label
            b = pooled['temporal'][sid]['labels']['action']['label'] == label
            if (category == 'gain' and not a and b) or (category == 'harm' and a and not b) or (category == 'control' and a and b and quality[sid]['ball_visible'] == 16):
                candidates.append(sid)
        chosen = min(candidates, key=lambda sid: hashlib.sha256(('20261101' + sid).encode()).hexdigest()) if candidates else None
        expected = next(r for r in inspection['selection'] if r['category'] == category)
        assert chosen == expected['selected'] and len(candidates) == expected['candidate_count']
        selection.append(expected)
    assert {c['id'] for c in inspection['clips']} == {s['selected'] for s in selection if s['selected']}
    for clip in inspection['clips']:
        assert len(clip['frames']) == 16 and all(f['time_ms'] is not None for f in clip['frames'])
        assert clip['truth'] == source[clip['id']]['labels']['action']['label']
        assert clip['quality'] == quality[clip['id']]
        for v in ['pointwise', 'temporal']:
            assert clip['predictions'][v] == pooled[v][clip['id']]['labels']['action']
    proof = dict(passed=True, date='2026-10-29', plan_sha256=PLAN_SHA,
                 native_summary_sha256=sha(FOLDER / 'summary.json'), samples=len(source), games=len(games), classes=labels,
                 archive_files_verified=len(export['files']), frozen_implementation_files_verified=len(plan['implementation_sha256']),
                 splits=split_proof, pooled_sklearn_metrics=pooled_metrics, fold_sklearn_metrics=metric_proof,
                 independent_bootstrap=independent_comparisons, predeclared_criterion_met=summary['predeclared_criterion_met'],
                 replay_checks=replay_proof, independently_verified_inspection_selection=selection,
                 native_strict_model_loads=read(FOLDER / 'checkpoint-checks.json'),
                 official_validation_used=False, official_test_used=False,
                 limits='Local checks validate saved native replay and CPU strict-load evidence, not a fresh full inference. G01 is development evidence; bootstrap excludes retraining and adaptive research history.')
    output = ROOT / 'reports/RELATIONEN/independent-check-2026-10-29.json'
    output.write_text(json.dumps(proof, indent=2), encoding='utf-8')
    print(json.dumps({k: proof[k] for k in ['passed', 'samples', 'games', 'pooled_sklearn_metrics', 'independent_bootstrap', 'predeclared_criterion_met', 'independently_verified_inspection_selection']}, indent=2))


if __name__ == '__main__':
    main()
