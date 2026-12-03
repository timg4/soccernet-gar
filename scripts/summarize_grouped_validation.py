"""Aggregate the frozen six-run experiment with paired match-cluster resampling."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_tracking_run import evaluate, index_rows
from prepare_tracking_run import CLASSES, sha256
from prepare_grouped_validation import validate_protocol


def paired_game_bootstrap(annotations, first, second, repeats=10000, seed=20261027):
    truth = index_rows(annotations)
    predictions = [index_rows(first), index_rows(second)]
    if any(p.keys() != truth.keys() for p in predictions):
        raise ValueError('Predictions must cover the same examples exactly')
    games = sorted({str(r['metadata']['game_id']) for r in truth.values()})
    game_index = {g: i for i, g in enumerate(games)}
    class_index = {c: i for i, c in enumerate(sorted(CLASSES))}
    support = np.zeros((len(games), len(CLASSES)), dtype=np.int64)
    correct = np.zeros((2, len(games), len(CLASSES)), dtype=np.int64)
    for sid, row in truth.items():
        game = game_index[str(row['metadata']['game_id'])]
        label = row['labels']['action']['label']
        cls = class_index[label]
        support[game, cls] += 1
        for variant, pred in enumerate(predictions):
            correct[variant, game, cls] += pred[sid]['labels']['action']['label'] == label
    rng = np.random.default_rng(seed)
    differences = []
    invalid = 0
    for start in range(0, repeats, 256):
        sampled = rng.integers(len(games), size=(min(256, repeats-start), len(games)))
        denominators = support[sampled].sum(axis=1)
        numerators = correct[:, sampled, :].sum(axis=2)
        complete = (denominators > 0).all(axis=1)
        invalid += int((~complete).sum())
        delta = ((numerators[1, complete]-numerators[0, complete]) / denominators[complete]).mean(axis=1)
        differences.extend((100*delta).tolist())
    result = {'unit': 'whole game, paired across variants', 'games': len(games),
              'repeats': repeats, 'seed': seed, 'incomplete_class_repeats': invalid,
              'incomplete_class_fraction': invalid/repeats,
              'interpretation': 'Descriptive uncertainty of fixed OOF predictions; does not include retraining or adaptive model selection.'}
    if differences and invalid/repeats <= 0.01:
        result['gain_pp_percentile_95_interval'] = np.quantile(differences, [.025, .975]).tolist()
        result['interval_conditioning'] = 'Complete ten-class resamples only; missing-class fraction reported above.'
    else:
        result['gain_pp_percentile_95_interval'] = None
        result['interval_conditioning'] = 'Withheld: too many resamples lack classes.'
    return result


def summarize(protocol_path: Path, ledger: Path, output: Path):
    if output.exists():
        raise ValueError('Refusing to overwrite an inspected assessment summary')
    protocol = validate_protocol(protocol_path)
    source = json.loads(Path(protocol['source']['path']).read_text())
    pooled = {v: {'data': []} for v in protocol['variants']}
    seen, folds = set(), []
    for line in ledger.read_text().splitlines():
        run = Path(line)
        audit = json.loads((run / 'manifest-audit.json').read_text())
        key = audit['fold'], audit['selection_monitor']
        if key in seen or audit['phase'] != 'internal_cv' or audit['protocol_sha256'] != sha256(protocol_path):
            raise ValueError('Unexpected, duplicate or non-frozen run')
        seen.add(key)
        report = json.loads((run / 'assessment/report.json').read_text())
        if (not report['inner_replay_passed'] or report['official_test_used'] or report['official_validation_used']
                or report['protocol_sha256'] != audit['protocol_sha256']
                or report['checkpoint_sha256'] != sha256(Path(report['checkpoint']))):
            raise ValueError('Invalid assessment provenance')
        pred = json.loads((run / 'assessment/predictions.json').read_text())
        annotations = json.loads(Path(audit['assessment']['path']).read_text())
        metric = evaluate(annotations, pred)
        if metric != report['metrics']:
            raise ValueError('Assessment results changed')
        pooled[key[1]]['data'].extend(pred['data'])
        folds.append({'fold': key[0], 'monitor': key[1], 'metrics': metric, 'run': str(run)})
    expected = {(f['fold'], v) for f in protocol['folds'] for v in protocol['variants']}
    if seen != expected:
        raise ValueError('All six pre-registered runs must finish before comparison')
    metrics = {v: evaluate(source, p) for v, p in pooled.items()}
    gains = []
    for number in range(3):
        by_variant = {r['monitor']: r['metrics']['balanced_accuracy'] for r in folds if r['fold'] == number}
        gains.append(100*(by_variant['balanced_accuracy']-by_variant['loss']))
    gain = 100*(metrics['balanced_accuracy']['balanced_accuracy']-metrics['loss']['balanced_accuracy'])
    bootstrap = paired_game_bootstrap(source, pooled['loss'], pooled['balanced_accuracy'])
    interval = bootstrap['gain_pp_percentile_95_interval']
    result = {'protocol_sha256': sha256(protocol_path), 'folds': folds, 'pooled_oof_metrics': metrics,
              'fold_gains_pp': gains, 'pooled_gain_pp': gain, 'game_cluster_bootstrap': bootstrap,
              'pre_registered_directional_criterion_met': gain > 0 and sum(g > 0 for g in gains) >= 2,
              'bootstrap_interval_excludes_zero': interval is not None and interval[0] > 0,
              'official_validation_used': False, 'official_test_used': False,
              'limitations': protocol['limitations'], 'summarizer_sha256': sha256(Path(__file__))}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    return {k: v for k, v in result.items() if k not in ('folds', 'pooled_oof_metrics')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--ledger', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.protocol, args.ledger, args.output), indent=2))
