"""Gate the two R01 smokes or compare every full run, including existing E01."""
import argparse
import json
from pathlib import Path

from prepare_relation_run import VARIANTS, read_plan, validate_r01
from prepare_tracking_run import sha256
from analyze_tracking_run import evaluate, index_rows
from summarize_grouped_validation import paired_game_bootstrap


def checked_result(run, plan_path, phase):
    audit, plan = validate_r01(run)
    result = json.loads((run / 'result.json').read_text())
    if (not result['complete'] or result['phase'] != phase or result['plan_sha256'] != sha256(plan_path)
        or not result['validation_replay_passed'] or not result['assessment_completed_once']
        or result['official_validation_used'] or result['official_test_used']):
        raise ValueError('Incomplete/different R01 result')
    if result['variant'] != audit['variant'] or result['fold'] != audit['fold']:
        raise ValueError('Changed result role')
    if result['parameters'] != plan['parameters'][audit['variant']] or result['common_initial_state_sha256'] != plan['common_initial_state_sha256']:
        raise ValueError('Different architecture/initialization')
    if sha256(Path(result['checkpoint'])) != result['checkpoint_sha256']:
        raise ValueError('Changed selected weights')
    replay = json.loads((run / 'validation-replay/replay-check.json').read_text())
    if not replay['passed'] or replay['label_mismatches'] or replay['max_confidence_difference'] > 1e-6 or replay['checkpoint_sha256'] != result['checkpoint_sha256']:
        raise ValueError('Failed checkpoint replay')
    report = json.loads((run / 'assessment/report.json').read_text())
    if report['checkpoint_sha256'] != result['checkpoint_sha256'] or not report['inner_replay_passed']:
        raise ValueError('Different outer model')
    pred = json.loads((run / 'assessment/predictions.json').read_text())
    ann = json.loads(Path(audit['assessment']['path']).read_text())
    if index_rows(pred).keys() != index_rows(ann).keys():
        raise ValueError('Incomplete outer IDs')
    return result, report, pred, ann


def smoke_success(plan_path, ledger, output):
    if output.exists():
        raise ValueError('Refusing to overwrite smoke proof')
    read_plan(plan_path)
    checks, seen, states = [], set(), set()
    for line in ledger.read_text().splitlines():
        run = Path(line)
        r, _, pred, _ = checked_result(run, plan_path, 'r01_smoke')
        if r['fold'] != 0 or r['variant'] in seen:
            raise ValueError('Need exactly the fold-zero smoke pair')
        seen.add(r['variant'])
        states.add(r['common_initial_state_sha256'])
        checks.append({'variant': r['variant'], 'parameters': r['parameters'],
            'result_path': str(run / 'result.json'), 'result_sha256': sha256(run / 'result.json'),
            'checkpoint_path': r['checkpoint'], 'checkpoint_sha256': r['checkpoint_sha256'],
            'label_mismatches': r['label_mismatches'], 'max_confidence_difference': r['max_confidence_difference'],
            'assessment_ids_checked': len(pred['data']), 'training_seconds': r['training_seconds'],
            'peak_allocated_gpu_bytes': r['peak_allocated_gpu_bytes']})
    if seen != set(VARIANTS) or len(states) != 1:
        raise ValueError('Missing smoke variant/common initialization')
    report = {'passed': True, 'plan_sha256': sha256(plan_path), 'common_initialization_equal': True,
        'functional_only': True, 'performance_scores_used_for_selection': False, 'checks': checks,
        'official_validation_used': False, 'official_test_used': False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


def summarize_full(plan_path, ledger, output):
    if output.exists():
        raise ValueError('Refusing to overwrite full summary')
    paths = [Path(line) for line in ledger.read_text().splitlines()]
    if len(paths) != 6 or any(not (p / 'result.json').is_file() for p in paths):
        raise ValueError('All six complete results required before scores')
    plan, protocol = read_plan(plan_path)
    source = json.loads(Path(plan['train_manifest_path']).read_text())
    pooled = {v: {'data': []} for v in (*VARIANTS, 'E01')}
    folds, seen = [], set()
    for path in paths:
        r, report, pred, ann = checked_result(path, plan_path, 'r01_full')
        key = (r['fold'], r['variant'])
        if key in seen:
            raise ValueError('Duplicate result')
        seen.add(key)
        metrics = evaluate(ann, pred)
        if metrics != report['metrics']:
            raise ValueError('Changed assessment metrics')
        pooled[r['variant']]['data'].extend(pred['data'])
        folds.append({'fold': r['fold'], 'variant': r['variant'], 'metrics': metrics,
            'run_dir': str(path), 'checkpoint_sha256': r['checkpoint_sha256'],
            'training_seconds': r['training_seconds'], 'peak_allocated_gpu_bytes': r['peak_allocated_gpu_bytes']})
    if seen != {(i, v) for i in range(3) for v in VARIANTS}:
        raise ValueError('Wrong complete comparison coverage')
    if {b['fold'] for b in plan['baseline_E01']} != set(range(3)) or len(plan['baseline_E01']) != 3:
        raise ValueError('Need all three registered E01 folds')
    for baseline in plan['baseline_E01']:
        for path, expected in baseline['files_sha256'].items():
            if sha256(Path(path)) != expected:
                raise ValueError('Changed E01 evidence: ' + path)
        report = json.loads(Path(baseline['report']).read_text())
        if (not report['inner_replay_passed'] or report['official_validation_used'] or report['official_test_used']
            or report['protocol_sha256'] != plan['grouped_protocol_sha256']
            or sha256(Path(report['checkpoint'])) != report['checkpoint_sha256']):
            raise ValueError('Invalid baseline model')
        ann = json.loads(Path(protocol['folds'][baseline['fold']]['splits']['assessment']['path']).read_text())
        pred = json.loads(Path(baseline['predictions']).read_text())
        if index_rows(pred).keys() != index_rows(ann).keys():
            raise ValueError('Baseline coverage differs')
        metrics = evaluate(ann, pred)
        if metrics != report['metrics']:
            raise ValueError('Changed E01 metric')
        pooled['E01']['data'].extend(pred['data'])
        folds.append({'fold': baseline['fold'], 'variant': 'E01', 'metrics': metrics,
            'checkpoint_sha256': report['checkpoint_sha256'], 'run_dir': baseline['run_dir']})
    metrics = {v: evaluate(source, p) for v, p in pooled.items()}
    comparisons = {}
    for first, second in [('pointwise', 'temporal'), ('E01', 'temporal'), ('E01', 'pointwise')]:
        gains = [100 * (next(f['metrics']['balanced_accuracy'] for f in folds if f['fold'] == i and f['variant'] == second)
            - next(f['metrics']['balanced_accuracy'] for f in folds if f['fold'] == i and f['variant'] == first)) for i in range(3)]
        gain = 100 * (metrics[second]['balanced_accuracy'] - metrics[first]['balanced_accuracy'])
        bootstrap = paired_game_bootstrap(source, pooled[first], pooled[second], **plan['bootstrap'])
        interval = bootstrap['gain_pp_percentile_95_interval']
        comparisons[second + '_minus_' + first] = {'gain_pp': gain, 'fold_gains_pp': gains,
            'directional_criterion_met': gain > 0 and sum(g > 0 for g in gains) >= 2,
            'strict_criterion_met': gain > 0 and sum(g > 0 for g in gains) >= 2 and interval is not None and interval[0] > 0,
            'game_cluster_bootstrap': bootstrap}
    result = {'complete': True, 'plan_sha256': sha256(plan_path),
        'protocol_sha256': plan['grouped_protocol_sha256'], 'folds': folds, 'pooled_oof_metrics': metrics,
        'comparisons': comparisons, 'predeclared_criterion_met':
            comparisons['temporal_minus_pointwise']['strict_criterion_met'] and comparisons['temporal_minus_E01']['directional_criterion_met'],
        'automatic_model_adoption': False, 'official_validation_used': False, 'official_test_used': False,
        'limitations': plan['limitations'], 'summarizer_sha256': sha256(Path(__file__))}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({'comparisons': comparisons, 'predeclared_criterion_met': result['predeclared_criterion_met']}, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--ledger', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    (smoke_success if a.smoke else summarize_full)(a.plan.resolve(), a.ledger.resolve(), a.output.resolve())
