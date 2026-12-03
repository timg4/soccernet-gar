"""G03 complete four-cell summary with exactly one proven, separately traced recovery run."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from aggregation_experiment import read_plan, validate, VARIANTS, PARENT_SHA
from aggregation_recovery import load_plan,verify_result
from role_experiment import validate as validate_parent
from prepare_tracking_run import sha256
from analyze_tracking_run import evaluate, index_rows
from gar_models.aggregation_protocol import CELLS, CONTRASTS, CANDIDATES, bootstrap_counts


def summarize(plan_path,recovery_path):
    plan, protocol = read_plan(plan_path); root = Path(plan['run_root'])
    recovery,_=load_plan(recovery_path); replacement=Path(recovery['run_root'])/'full/fold-1-completed'
    verify_result(replacement,recovery_path)
    target=Path(recovery['run_root'])/'summary.json'
    if target.exists(): raise ValueError('Never overwrite an inspected G03 summary')
    runs = [(fold, variant, reduction,
             root/'full'/f'fold-{fold}-{variant}' if reduction == 'mean' else
             Path(next(r['run_dir'] for r in plan['control_runs'] if r['fold'] == fold and r['variant'] == variant)))
            for fold in range(3) for variant in VARIANTS for reduction in ['sum', 'mean']]
    runs=[(f,v,r,replacement if (f,v,r)==(1,'completed','mean') else path) for f,v,r,path in runs]
    if not all((run/'result.json').is_file() for _, _, _, run in runs):
        raise ValueError('All six new MEAN runs and six frozen SUM controls required')
    source = json.loads(Path(plan['source_manifest']).read_text()); truth = index_rows(source)
    pooled = {cell: {'data': []} for cell in CELLS}; folds = []
    for fold, variant, reduction, run in runs:
        audit, _ = (validate if reduction == 'mean' else validate_parent)(run)
        expected_plan = sha256(plan_path) if reduction == 'mean' else PARENT_SHA
        result = json.loads((run/'result.json').read_text()); report = json.loads((run/'assessment/report.json').read_text())
        assert result['complete'] and result['outer_assessment_performed'] and result['replay']['passed']
        assert result['plan_sha256'] == report['plan_sha256'] == expected_plan
        assert result['fold'] == audit['fold'] == fold and result['variant'] == audit['variant'] == variant
        assert result['parameters'] == 180510 and result['initial_state_sha256'] == plan['initial_state_sha256']
        assert not result['official_validation_used'] and not result['official_test_used']
        checkpoint = Path(result['checkpoint']); assert sha256(checkpoint) == result['checkpoint_sha256'] == report['checkpoint_sha256']
        state = torch.load(checkpoint, map_location='cpu', weights_only=True); meta = state['gar_model']
        assert meta['plan_sha256'] == expected_plan and meta['variant'] == variant
        assert all(torch.isfinite(v).all() for v in state['state_dict'].values())
        if reduction == 'mean': assert meta['aggregation'] == result['aggregation'] == 'mean'
        else: assert meta['factory'] == 'opensportslib.models.base.tracking.TrackingModel'
        ann = json.loads(Path(audit['assessment']['path']).read_text()); pred = json.loads((run/'assessment/predictions.json').read_text())
        assert audit['assessment'] == protocol['folds'][fold]['splits']['assessment']
        assert index_rows(ann).keys() == index_rows(pred).keys()
        metrics = evaluate(ann, pred); assert metrics == report['metrics']
        cell = variant+'_'+reduction; pooled[cell]['data'].extend(pred['data'])
        folds.append(dict(fold=fold, cell=cell, metrics=metrics, checkpoint_sha256=sha256(checkpoint), reused_control=reduction == 'sum'))
    assert all(len(p['data']) == len(truth) == 62159 for p in pooled.values())
    metrics = {cell: evaluate(source, predictions) for cell, predictions in pooled.items()}
    games = sorted({str(row['metadata']['game_id']) for row in truth.values()}); labels = sorted({row['labels']['action']['label'] for row in truth.values()})
    assert len(games) == 45 and len(labels) == 10
    gindex = {g: i for i, g in enumerate(games)}; cindex = {c: i for i, c in enumerate(labels)}
    support = np.zeros((45, 10), dtype=np.int64); correct = np.zeros((4, 45, 10), dtype=np.int64)
    predictions = [index_rows(pooled[cell]) for cell in CELLS]
    for sid, row in truth.items():
        gi = gindex[str(row['metadata']['game_id'])]; label = row['labels']['action']['label']; ci = cindex[label]
        support[gi, ci] += 1
        for vi, pred in enumerate(predictions): correct[vi, gi, ci] += pred[sid]['labels']['action']['label'] == label
    boot = bootstrap_counts(support, correct, **plan['bootstrap']); comparisons = {}
    for name, coefficients in CONTRASTS.items():
        gain = float(100 * np.dot(coefficients, [metrics[cell]['balanced_accuracy'] for cell in CELLS]))
        byfold = [float(100 * np.dot(coefficients, [next(f['metrics']['balanced_accuracy'] for f in folds if f['fold'] == i and f['cell'] == cell) for cell in CELLS])) for i in range(3)]
        interval = boot['comparisons'][name]['interval_97_5']
        comparisons[name] = dict(gain_pp=gain, fold_gains_pp=byfold, **boot['comparisons'][name],
                                 candidate_vs_E01=name in CANDIDATES,
                                 criterion_met=(gain > 0 and sum(v > 0 for v in byfold) >= 2 and interval is not None and interval[0] > 0) if name in CANDIDATES else None)
    summary = dict(complete=True, plan_sha256=sha256(plan_path), cells=list(CELLS), folds=folds, pooled_oof_metrics=metrics,
                   comparisons=comparisons, whole_game_bootstrap=boot, class_order=labels, game_order=games,
                   support_by_game=support.tolist(), correct_by_cell_game_class=correct.tolist(),
                   recovery_plan_sha256=sha256(recovery_path), recovered_run=str(replacement), automatic_adoption=False, reused_sum_controls=True, official_validation_used=False, official_test_used=False,
                   limitations=plan['limitations'])
    target.write_text(json.dumps(summary, indent=2)); print(json.dumps(comparisons, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--plan', type=Path, required=True);p.add_argument('--recovery',type=Path,required=True)
    args=p.parse_args();summarize(args.plan.resolve(),args.recovery.resolve())
