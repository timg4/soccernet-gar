"""Independent local E02 probability, identity, sklearn-metric and game-bootstrap checks."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main(folder, plan_path):
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    summary = json.loads((folder / 'summary.json').read_text())
    assert summary['complete'] and summary['plan_sha256'] == sha(plan_path)
    assert plan['weights'] == {'E01': .5, 'temporal': .5} and not plan['training']
    source_path = ROOT / 'runs/r01-results-20261029/source-train.json'
    assert sha(source_path) == plan['source_manifest_sha256']
    source = {r['id']: r for r in json.loads(source_path.read_text())['data']}
    labels = sorted({r['labels']['action']['label'] for r in source.values()})
    assert labels == plan['canonical_classes'] and len(labels) == 10 and len(source) == 62159
    archive = plan_path.with_suffix('.source.zip')
    assert sha(archive) == plan['source_archive_sha256']
    with zipfile.ZipFile(archive) as z:
        for name, expected in plan['implementation_sha256'].items():
            assert hashlib.sha256(z.read(name)).hexdigest() == sha(ROOT / name) == expected
    pools = {v: {} for v in ['E01', 'temporal', 'mixture']}
    checks = []

    def verify_metrics(truth, predictions, expected):
        ids = sorted(truth)
        assert set(ids) == set(predictions)
        y = [truth[s]['labels']['action']['label'] for s in ids]
        p = [predictions[s] for s in ids]
        actual = dict(balanced_accuracy=balanced_accuracy_score(y, p), accuracy=accuracy_score(y, p),
                      macro_f1=f1_score(y, p, labels=labels, average='macro'))
        for key, value in actual.items():
            assert abs(value - expected[key]) < 1e-12
        cm = confusion_matrix(y, p, labels=labels)
        assert cm.tolist() == expected['confusion_matrix']
        for i, row in enumerate(expected['per_class']):
            n, m, k = int(cm[i].sum()), int(cm[:, i].sum()), int(cm[i, i])
            assert row['label'] == labels[i] and row['support'] == n and row['correct'] == k and row['predicted'] == m
            for key, value in dict(recall=k/n, precision=k/m if m else 0, f1=2*k/(n+m)).items():
                assert abs(row[key] - value) < 1e-12
        return actual

    for fold in range(3):
        result = json.loads((folder / f'fold-{fold}/result.json').read_text())
        assert result['complete'] and result['plan_sha256'] == sha(plan_path) and not result['training']
        path = folder / f'fold-{fold}/probabilities.npz'
        assert sha(path) == result['probabilities_sha256']
        spec = plan['folds'][fold]
        roles = {}
        for role, entry in spec['splits'].items():
            manifest = ROOT / f'runs/r01-results-20261029/fold-{fold}/manifests/{role}.json'
            assert sha(manifest) == entry['sha256']
            rows = json.loads(manifest.read_text())['data']
            roles[role] = {str(r['metadata']['game_id']) for r in rows}
            assert {r['id'] for r in rows} == {sid for sid, r in source.items() if str(r['metadata']['game_id']) in roles[role]}
        assert [len(roles[r]) for r in ['train', 'valid', 'assessment']] == [24, 6, 15]
        assert not roles['train'] & roles['valid'] and not roles['train'] & roles['assessment'] and not roles['valid'] & roles['assessment']
        with np.load(path, allow_pickle=False) as a:
            ids = a['ids'].tolist(); order = a['classes'].tolist()
            assert order == labels and len(ids) == len(set(ids)) == result['samples']
            assert set(ids) == {sid for sid, r in source.items() if str(r['metadata']['game_id']) in roles['assessment']}
            p = {v: np.asarray(a[v], dtype=np.float64) for v in ['E01', 'temporal']}
        for v in p:
            assert p[v].shape == (len(ids), 10) and np.isfinite(p[v]).all() and (p[v] >= 0).all() and (p[v] <= 1).all()
            assert np.allclose(p[v].sum(1), 1, atol=2e-6, rtol=0)
            replay = result['replay'][v]
            assert replay['label_mismatches'] == 0 and replay['max_confidence_difference'] <= 1e-5 and replay['strict_load']
            assert replay['checkpoint_sha256'] == spec['models'][v]['checkpoint_sha256']
            old_path = ROOT / f'runs/r01-results-20261029/fold-{fold}-{v}/assessment/predictions.json'
            assert sha(old_path) == spec['models'][v]['previous_predictions_sha256']
            old = {r['id']: r['labels']['action'] for r in json.loads(old_path.read_text())['data']}
            assert set(old) == set(ids)
            assert all(labels[int(k)] == old[sid]['label'] for sid, k in zip(ids, p[v].argmax(1)))
            delta = max(abs(float(p[v][j, k]) - old[sid]['confidence']) for j, (sid, k) in enumerate(zip(ids, p[v].argmax(1))))
            assert abs(delta - replay['max_confidence_difference']) < 1e-12
        # Independent arithmetic and explicit first-in-canonical-order tie handling.
        p['mixture'] = np.stack([p['E01'], p['temporal']]).mean(axis=0, dtype=np.float64)
        for v, values in p.items():
            pred = {sid: labels[int(np.flatnonzero(row == row.max())[0])] for sid, row in zip(ids, values)}
            assert not set(pred) & set(pools[v]); pools[v].update(pred)
            truth = {sid: source[sid] for sid in ids}
            expected = next(r['metrics'] for r in summary['folds'] if r['fold'] == fold and r['variant'] == v)
            verify_metrics(truth, pred, expected)
        checks.append(dict(fold=fold, samples=len(ids), replay_passed=True, disjoint_games=True))
    actual_metrics = {v: verify_metrics(source, pred, summary['pooled_oof_metrics'][v]) for v, pred in pools.items()}
    games = sorted({str(r['metadata']['game_id']) for r in source.values()})
    gi = {g: i for i, g in enumerate(games)}; ci = {c: i for i, c in enumerate(labels)}
    support = np.zeros((45, 10), dtype=np.int64); difference = np.zeros_like(support)
    for sid, row in source.items():
        g, c = gi[str(row['metadata']['game_id'])], ci[row['labels']['action']['label']]
        support[g, c] += 1
        difference[g, c] += int(pools['mixture'][sid] == labels[c]) - int(pools['E01'][sid] == labels[c])
    rng = np.random.default_rng(plan['bootstrap']['seed'])
    values = []; incomplete = 0
    for draws in rng.integers(45, size=(plan['bootstrap']['repeats'], 45)):
        weights = np.bincount(draws, minlength=45); den = weights @ support
        if (den == 0).any():
            incomplete += 1; continue
        values.append(100 * np.mean((weights @ difference) / den))
    interval = np.quantile(values, [.025, .975]).tolist() if incomplete / plan['bootstrap']['repeats'] <= .01 else None
    assert incomplete == summary['game_cluster_bootstrap']['incomplete_class_repeats']
    assert np.allclose(interval, summary['game_cluster_bootstrap']['gain_pp_percentile_95_interval'], atol=1e-12, rtol=0)
    gain = 100 * (actual_metrics['mixture']['balanced_accuracy'] - actual_metrics['E01']['balanced_accuracy'])
    assert abs(gain - summary['gain_pp']) < 1e-12
    assert summary['predeclared_criterion_met'] == (gain > 0 and sum(g > 0 for g in summary['fold_gains_pp']) >= 2 and interval[0] > 0)
    proof = dict(passed=True, plan_sha256=sha(plan_path), samples=62159, games=45, classes=10, folds=checks,
                 pooled_sklearn_metrics=actual_metrics, independently_recomputed_bootstrap=interval,
                 gain_pp=gain, criterion_met=summary['predeclared_criterion_met'],
                 official_validation_used=False, official_test_used=False)
    target = ROOT / 'reports/ENSEMBLE/independent-check-2026-10-29.json'
    target.write_text(json.dumps(proof, indent=2), encoding='utf-8'); print(json.dumps(proof, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--run-dir', type=Path, required=True); p.add_argument('--plan', type=Path, required=True)
    a = p.parse_args(); main(a.run_dir.resolve(), a.plan.resolve())
