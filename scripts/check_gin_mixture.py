"""Independent local G04 probability, identity, sklearn-metric and game-bootstrap checks."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path,PurePosixPath
import zipfile
import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main(folder, plan_path):
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    summary = json.loads((folder / 'summary.json').read_text())
    assert summary['complete'] and summary['plan_sha256'] == sha(plan_path)
    export=json.loads((folder/'export-manifest.json').read_text())
    assert export['complete'] and sha(folder/'g04-results-20261031.tar.gz')==export['archive_sha256']
    for name,digest in export['files'].items():assert sha(folder/name)==digest,name
    assert sha(folder/'g03-independent-check.json')==plan['g03_independent_check_sha256']
    assert sha(folder/'g03-summary.json')==plan['g03_summary_sha256']
    assert sha(folder/'g03-plan.json')==plan['g03_plan_sha256']
    assert plan['weights'] == {'E01': .5, 'MEAN': .5} and not plan['training']
    assert summary['weights']==plan['weights'] and not summary['training'] and not summary['automatic_adoption']
    assert not summary['official_validation_used'] and not summary['official_test_used']
    assert plan['bootstrap']=={'repeats':10000,'seed':20261031}
    source_path = folder / 'source-train.json'
    assert sha(source_path) == plan['source_manifest_sha256']
    source = {r['id']: r for r in json.loads(source_path.read_text())['data']}
    labels = sorted({r['labels']['action']['label'] for r in source.values()})
    assert labels == plan['canonical_classes'] and len(labels) == 10 and len(source) == 62159
    archive = plan_path.with_suffix('.source.zip')
    assert sha(archive) == plan['source_archive_sha256']
    with zipfile.ZipFile(archive) as z:
        for name, expected in plan['implementation_sha256'].items():
            assert hashlib.sha256(z.read(name)).hexdigest() == sha(ROOT / name) == expected
    pools = {v: {} for v in ['E01', 'MEAN', 'mixture']}
    checks = []
    replay_checks=[];verified_g03=json.loads((folder/'g03-independent-check.json').read_text())
    source_g03=json.loads((folder/'g03-plan.json').read_text())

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
        pergame={}
        for sid in ids:
            game=str(truth[sid]['metadata']['game_id']);entry=pergame.setdefault(game,dict(samples=0,correct=0))
            entry['samples']+=1;entry['correct']+=int(truth[sid]['labels']['action']['label']==predictions[sid])
        assert pergame==expected['per_game_counts'] and expected['samples']==len(ids)
        return actual

    for fold in range(3):
        result = json.loads((folder / f'fold-{fold}/result.json').read_text())
        assert result['complete'] and result['plan_sha256'] == sha(plan_path) and not result['training']
        assert result['fold']==fold and result['cpu_only'] and result['verified_original_inputs_exact']
        assert not result['official_validation_used'] and not result['official_test_used']
        path = folder / f'fold-{fold}/probabilities.npz'
        assert sha(path) == result['probabilities_sha256']
        spec = plan['folds'][fold]
        roles = {}
        for role, entry in spec['splits'].items():
            manifest = folder / f'fold-{fold}/manifests/{role}.json'
            assert sha(manifest) == entry['sha256']
            rows = json.loads(manifest.read_text())['data']
            assert all(row==source[row['id']] for row in rows)
            roles[role] = {str(r['metadata']['game_id']) for r in rows}
            assert {r['id'] for r in rows} == {sid for sid, r in source.items() if str(r['metadata']['game_id']) in roles[role]}
        assert [len(roles[r]) for r in ['train', 'valid', 'assessment']] == [24, 6, 15]
        assert not roles['train'] & roles['valid'] and not roles['train'] & roles['assessment'] and not roles['valid'] & roles['assessment']
        blind=json.loads((folder/f'fold-{fold}/inputs.json').read_text())['data']
        assert all(set(row)=={'id','inputs'} and row['inputs']==source[row['id']]['inputs'] for row in blind)
        assert len(blind)==len({r['id'] for r in blind})==result['samples']
        assert {r['id'] for r in blind}=={sid for sid,r in source.items() if str(r['metadata']['game_id']) in roles['assessment']}
        config=yaml.safe_load((folder/f'fold-{fold}/inference.yaml').read_text())
        assert config['SYSTEM']['device']=='cpu' and config['SYSTEM']['gpu']['count']==0
        reference=yaml.safe_load((ROOT/'configs/upstream_tracking.yaml').read_text())
        assert config['MODEL']==reference['MODEL'] and config['DATA']['inputs']==reference['DATA']['inputs']
        assert all(split['source_path']==str(PurePosixPath(plan['source_manifest']).parent) for split in config['DATA']['common']['splits'].values())
        technical={min((row['id'] for row in blind if source[row['id']]['labels']['action']['label']==label),key=lambda sid:hashlib.sha256(sid.encode()).digest()) for label in labels}
        technical.update({r['id'] for r in blind}&set(plan['technical_known_ids']))
        started=json.loads((folder/f'fold-{fold}/started.json').read_text())
        assert started['technical_ids']==sorted(technical) and started['verified_original_inputs_exact'] and started['cpu_only'] and not started['training']
        with np.load(path, allow_pickle=False) as a:
            ids = a['ids'].tolist(); order = a['classes'].tolist()
            assert order == labels and len(ids) == len(set(ids)) == result['samples']
            assert set(ids) == {sid for sid, r in source.items() if str(r['metadata']['game_id']) in roles['assessment']}
            p = {v: np.asarray(a[v], dtype=np.float64) for v in ['E01', 'MEAN']}
        for v in p:
            assert p[v].shape == (len(ids), 10) and np.isfinite(p[v]).all() and (p[v] >= 0).all() and (p[v] <= 1).all()
            assert np.allclose(p[v].sum(1), 1, atol=2e-6, rtol=0)
            replay = result['replay'][v]
            assert replay['label_mismatches'] == 0 and replay['max_confidence_difference'] <= 1e-5 and replay['strict_load']
            assert replay['checkpoint_sha256'] == spec['models'][v]['checkpoint_sha256']
            old_path = folder / f'components/fold-{fold}-{v}/previous-predictions.json'
            assert sha(old_path) == spec['models'][v]['previous_predictions_sha256']
            old = {r['id']: r['labels']['action'] for r in json.loads(old_path.read_text())['data']}
            assert set(old) == set(ids)
            priority=spec['models'][v]['classes'];columns=np.asarray([labels.index(c) for c in priority])
            winners=columns[p[v][:,columns].argmax(1)]
            assert all(labels[int(k)] == old[sid]['label'] for sid,k in zip(ids,winners))
            delta=max(abs(float(p[v][j,k])-old[sid]['confidence']) for j,(sid,k) in enumerate(zip(ids,winners)))
            component=folder/f'components/fold-{fold}-{v}'
            for key,file in [('checkpoint','checkpoint.pt'),('config','config.yaml'),('checkpoint_config','checkpoint-config.yaml'),('manifest_audit','manifest-audit.json'),('result','result.json')]:
                assert sha(component/file)==spec['models'][v][key+'_sha256']
            state=torch.load(component/'checkpoint.pt',map_location='cpu',weights_only=True);meta=state['gar_model']
            assert state['monitor']=='balanced_accuracy' and state['mode']=='max' and all(torch.isfinite(t).all() for t in state['state_dict'].values())
            assert meta['classes']==priority and meta['variant']=='original' and meta['plan_sha256']==spec['models'][v]['training_plan_sha256']
            assert meta['initial_state_sha256']==source_g03['initial_state_sha256']
            if v=='MEAN':assert meta['aggregation']=='mean' and spec['models'][v]['reduction']=='mean'
            else:assert meta['factory']=='opensportslib.models.base.tracking.TrackingModel' and spec['models'][v]['reduction']=='sum'
            saved_config=yaml.safe_load((component/'checkpoint-config.yaml').read_text());assert saved_config['DATA']['common']['classes']==priority
            cell='original_sum' if v=='E01' else 'original_mean'
            old_strict=next(c for c in verified_g03['strict_checkpoint_checks'] if c['fold']==fold and c['cell']==cell)
            assert old_strict['strict_cpu_load'] and old_strict['checkpoint_sha256']==sha(component/'checkpoint.pt')
            assert abs(delta - replay['max_confidence_difference']) < 1e-12
            replay_checks.append(dict(fold=fold,component=v,ids=len(ids),label_mismatches=0,max_confidence_difference=delta,checkpoint_sha256=sha(component/'checkpoint.pt')))
        # Independent arithmetic and explicit first-in-canonical-order tie handling.
        p['mixture'] = np.stack([p['E01'], p['MEAN']]).mean(axis=0, dtype=np.float64)
        for v, values in p.items():
            priority=spec['models'][v]['classes'] if v!='mixture' else labels
            columns=np.asarray([labels.index(c) for c in priority])
            pred={sid:priority[int(np.flatnonzero(row[columns]==row.max())[0])] for sid,row in zip(ids,values)}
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
    if interval is None:assert summary['game_cluster_bootstrap']['gain_pp_percentile_95_interval'] is None
    else:assert np.allclose(interval, summary['game_cluster_bootstrap']['gain_pp_percentile_95_interval'], atol=1e-12, rtol=0)
    gain = 100 * (actual_metrics['mixture']['balanced_accuracy'] - actual_metrics['E01']['balanced_accuracy'])
    assert abs(gain - summary['gain_pp']) < 1e-12
    gains=[100*(next(f['metrics']['balanced_accuracy'] for f in summary['folds'] if f['fold']==i and f['variant']=='mixture')-next(f['metrics']['balanced_accuracy'] for f in summary['folds'] if f['fold']==i and f['variant']=='E01')) for i in range(3)]
    assert np.allclose(gains,summary['fold_gains_pp'],atol=1e-12,rtol=0)
    assert summary['predeclared_criterion_met'] == (gain > 0 and sum(g > 0 for g in gains) >= 2 and interval is not None and interval[0] > 0)
    proof = dict(passed=True, plan_sha256=sha(plan_path), samples=62159, games=45, classes=10, folds=checks,
                 pooled_sklearn_metrics=actual_metrics, independently_recomputed_bootstrap=interval,
                 gain_pp=gain, criterion_met=summary['predeclared_criterion_met'],
                 replay_checks=replay_checks,fold_gains_pp=gains,missing_class_bootstrap_draws=incomplete,
                 files_verified=len(export['files']),implementation_files=len(plan['implementation_sha256']),
                 canonical_mixture_ties_and_native_component_ties_verified=True,
                 official_validation_used=False, official_test_used=False)
    target = ROOT / 'reports/GNN/G04/independent-check-20261031.json'
    target.write_text(json.dumps(proof, indent=2), encoding='utf-8'); print(json.dumps(proof, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--run-dir', type=Path, required=True); p.add_argument('--plan', type=Path, required=True)
    a = p.parse_args(); main(a.run_dir.resolve(), a.plan.resolve())
