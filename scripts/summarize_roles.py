"""G02 all-six-only pooled and fold metrics with a paired whole-game bootstrap."""
import argparse
import json
from pathlib import Path
from role_experiment import read_plan,validate,VARIANTS
from prepare_tracking_run import sha256
from analyze_tracking_run import evaluate,index_rows
from summarize_grouped_validation import paired_game_bootstrap


def summarize(plan_path):
    plan,protocol=read_plan(plan_path);root=Path(plan['run_root']);target=root/'summary.json'
    if target.exists():raise ValueError('Never overwrite an inspected result')
    runs=[root/'full'/f'fold-{i}-{v}' for i in range(3) for v in VARIANTS]
    if not all((r/'result.json').is_file() for r in runs):raise ValueError('All six complete runs required before scores')
    pooled={v:{'data':[]} for v in VARIANTS};folds=[]
    for run in runs:
        audit,_=validate(run);result=json.loads((run/'result.json').read_text());report=json.loads((run/'assessment/report.json').read_text())
        assert result['complete'] and result['outer_assessment_performed'] and result['replay']['passed']
        assert result['plan_sha256']==sha256(plan_path) and sha256(Path(result['checkpoint']))==result['checkpoint_sha256']==report['checkpoint_sha256']
        assert not result['official_validation_used'] and not result['official_test_used']
        ann=json.loads(Path(audit['assessment']['path']).read_text());pred=json.loads((run/'assessment/predictions.json').read_text())
        metrics=evaluate(ann,pred);assert metrics==report['metrics'];pooled[audit['variant']]['data'].extend(pred['data'])
        folds.append(dict(fold=audit['fold'],variant=audit['variant'],metrics=metrics,run_dir=str(run),checkpoint_sha256=result['checkpoint_sha256']))
    source=json.loads(Path(plan['source_manifest']).read_text());metrics={v:evaluate(source,p) for v,p in pooled.items()}
    gains=[100*(next(f['metrics']['balanced_accuracy'] for f in folds if f['fold']==i and f['variant']=='completed')-
                next(f['metrics']['balanced_accuracy'] for f in folds if f['fold']==i and f['variant']=='original')) for i in range(3)]
    gain=100*(metrics['completed']['balanced_accuracy']-metrics['original']['balanced_accuracy'])
    bootstrap=paired_game_bootstrap(source,pooled['original'],pooled['completed'],**plan['bootstrap']);ci=bootstrap['gain_pp_percentile_95_interval']
    summary=dict(complete=True,plan_sha256=sha256(plan_path),folds=folds,pooled_oof_metrics=metrics,gain_pp=gain,fold_gains_pp=gains,
                 game_cluster_bootstrap=bootstrap,predeclared_criterion_met=gain>0 and sum(g>0 for g in gains)>=2 and ci is not None and ci[0]>0,
                 automatic_adoption=False,official_validation_used=False,official_test_used=False,limitations=plan['limitations'])
    target.write_text(json.dumps(summary,indent=2));print(json.dumps({k:summary[k] for k in ['gain_pp','fold_gains_pp','predeclared_criterion_met']},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);a=p.parse_args();summarize(a.plan.resolve())
