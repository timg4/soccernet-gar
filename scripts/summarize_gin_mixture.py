"""Report the single frozen G04 SUM/MEAN mixture only after all probability replays pass."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gin_mixture_plan import checked_plan
from prepare_tracking_run import sha256
from analyze_tracking_run import evaluate, index_rows
from summarize_grouped_validation import paired_game_bootstrap
from gar_models.fixed_ensemble import canonical_probabilities, equal_mixture
from gar_models.gin_mixture import predictions as make_predictions


def summarize(plan_path, expected_sha, run):
    plan = checked_plan(plan_path, expected_sha)
    if (run / 'summary.json').exists():
        raise ValueError('Never overwrite an inspected ensemble summary')
    checks = [json.loads((run / f'fold-{i}/result.json').read_text()) for i in range(3)]
    if not all(c['complete'] and c['fold'] == i and c['plan_sha256'] == expected_sha for i, c in enumerate(checks)):
        raise ValueError('All three frozen replays must complete before any quality comparison')
    source = json.loads(Path(plan['source_manifest']).read_text())
    pooled = {v: {'data': []} for v in ['E01', 'MEAN', 'mixture']}
    folds = []
    classes = plan['canonical_classes']
    for i, check in enumerate(checks):
        folder = run / f'fold-{i}'
        if sha256(folder / 'probabilities.npz') != check['probabilities_sha256']:
            raise ValueError('Changed probability output')
        for name, replay in check['replay'].items():
            if replay['label_mismatches'] or replay['max_confidence_difference'] > 1e-5 or not replay['strict_load']:
                raise ValueError('Failed component replay')
        spec = plan['folds'][i]
        ann = json.loads(Path(spec['splits']['assessment']['path']).read_text())
        with np.load(folder / 'probabilities.npz', allow_pickle=False) as arrays:
            ids = arrays['ids'].tolist()
            probs = {v: canonical_probabilities(arrays[v], arrays['classes'].tolist(), classes) for v in ['E01', 'MEAN']}
        probs['mixture'] = equal_mixture(probs['E01'], probs['MEAN'])
        predictions = {}
        for v, p in probs.items():
            priority=spec['models'][v]['classes'] if v!='mixture' else classes
            predictions[v]=make_predictions(ids,p,classes,priority)
            if v != 'mixture':
                old = json.loads(Path(spec['models'][v]['previous_predictions']).read_text())
                before, after = index_rows(old), index_rows(predictions[v])
                if before.keys() != after.keys() or any(before[s]['labels']['action']['label'] != after[s]['labels']['action']['label'] for s in before):
                    raise ValueError('Aligned component classes differ from history')
                assert max(abs(before[s]['labels']['action']['confidence']-after[s]['labels']['action']['confidence']) for s in before)<=1e-5
            metrics = evaluate(ann, predictions[v])
            folds.append(dict(fold=i, variant=v, metrics=metrics))
            pooled[v]['data'].extend(predictions[v]['data'])
    metrics = {v: evaluate(source, p) for v, p in pooled.items()}
    fold_gains = [100 * (next(f['metrics']['balanced_accuracy'] for f in folds if f['fold'] == i and f['variant'] == 'mixture')
                        - next(f['metrics']['balanced_accuracy'] for f in folds if f['fold'] == i and f['variant'] == 'E01')) for i in range(3)]
    gain = 100 * (metrics['mixture']['balanced_accuracy'] - metrics['E01']['balanced_accuracy'])
    bootstrap = paired_game_bootstrap(source, pooled['E01'], pooled['mixture'], **plan['bootstrap'])
    ci = bootstrap['gain_pp_percentile_95_interval']
    passed = gain > 0 and sum(g > 0 for g in fold_gains) >= 2 and ci is not None and ci[0] > 0
    summary = dict(complete=True, plan_sha256=expected_sha, weights=plan['weights'],
                   primary='mixture minus E01 pooled ten-class BA', gain_pp=gain, fold_gains_pp=fold_gains,
                   predeclared_criterion_met=passed, pooled_oof_metrics=metrics, folds=folds,
                   game_cluster_bootstrap=bootstrap, automatic_adoption=False,
                   cpu_inference_seconds=sum(c['cpu_inference_seconds'] for c in checks),
                   training=False, official_validation_used=False, official_test_used=False, limitations=plan['limitations'])
    (run / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ['gain_pp', 'fold_gains_pp', 'game_cluster_bootstrap', 'predeclared_criterion_met']}, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True); p.add_argument('--plan-sha256', required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    a = p.parse_args(); summarize(a.plan.resolve(), a.plan_sha256, a.run_dir.resolve())
