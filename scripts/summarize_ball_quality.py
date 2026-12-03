"""Q03 gates and fixed six-run comparison; never select from partial outer results."""
from __future__ import annotations
import argparse
import gzip
import json
from pathlib import Path

from prepare_ball_quality_run import VARIANTS,validate_q03,read_plan
from prepare_tracking_run import CLASSES,sha256
from analyze_tracking_run import evaluate,index_rows
from summarize_grouped_validation import paired_game_bootstrap


def checked_result(path,plan_path,phase):
    audit,plan=validate_q03(path)
    result_path=path/'result.json';result=json.loads(result_path.read_text())
    if (not result['complete'] or result['phase']!=phase or result['plan_sha256']!=sha256(plan_path)
            or not result['validation_replay_passed'] or not result['assessment_completed_once']
            or result['official_validation_used'] or result['official_test_used']):
        raise ValueError('Incomplete or different Q03 result')
    if result['variant']!=audit['variant'] or result['fold']!=audit['fold']:raise ValueError('Different result role')
    checkpoint=Path(result['checkpoint'])
    if sha256(checkpoint)!=result['checkpoint_sha256']:raise ValueError('Selected checkpoint changed')
    replay=json.loads((path/'validation-replay/replay-check.json').read_text())
    if not replay['passed'] or replay['label_mismatches'] or replay['max_confidence_difference']>1e-6:
        raise ValueError('Failed checkpoint replay')
    report=json.loads((path/'assessment/report.json').read_text())
    if report['checkpoint_sha256']!=result['checkpoint_sha256'] or not report['inner_replay_passed']:
        raise ValueError('Wrong outer checkpoint')
    predictions=json.loads((path/'assessment/predictions.json').read_text())
    annotations=json.loads(Path(audit['assessment']['path']).read_text())
    if index_rows(predictions).keys()!=index_rows(annotations).keys():raise ValueError('Different outer IDs')
    return audit,result,report,predictions,annotations


def smoke_success(plan_path,ledger,output):
    if output.exists():raise ValueError('Refusing to overwrite smoke proof')
    read_plan(plan_path);checks=[];states=set();seen=set()
    for line in ledger.read_text().splitlines():
        path=Path(line);audit,r,report,pred,ann=checked_result(path,plan_path,'q03_smoke')
        if r['variant'] in seen or r['fold']!=0:raise ValueError('Need exactly the fixed fold-0 smoke pair')
        seen.add(r['variant']);states.add(r['initial_state_sha256'])
        checks.append({'variant':r['variant'],'parameters':r['parameters'],
                       'label_mismatches':r['label_mismatches'],'max_confidence_difference':r['max_confidence_difference'],
                       'result_path':str(path/'result.json'),'result_sha256':sha256(path/'result.json'),
                       'checkpoint':r['checkpoint'],'checkpoint_sha256':r['checkpoint_sha256'],
                       'assessment_ids_checked':len(pred['data'])})
    if seen!=set(VARIANTS) or len(states)!=1:raise ValueError('Smoke pair does not share initialization')
    result={'passed':True,'plan_sha256':sha256(plan_path),'checks':checks,
            'same_initial_state':True,'official_validation_used':False,'official_test_used':False,
            'functional_only':True,'performance_scores_used_for_selection':False}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


def subset_metrics(annotations,first,second):
    truth=index_rows(annotations);predictions=[index_rows(first),index_rows(second)]
    if any(p.keys()!=truth.keys() for p in predictions):raise ValueError('Different quality-subgroup IDs')
    counts={label:sum(r['labels']['action']['label']==label for r in truth.values()) for label in sorted(CLASSES)}
    result={'samples':len(truth),'class_support':counts,'complete_ten_classes':all(counts.values())}
    if not truth:
        result.update(metrics=None,per_class=[]);return result
    result['per_class']=[{'label':label,'support':n,
        'constant_correct':sum(p['labels']['action']['label']==label and predictions[0][sid]['labels']['action']['label']==label for sid,p in truth.items()),
        'real_correct':sum(p['labels']['action']['label']==label and predictions[1][sid]['labels']['action']['label']==label for sid,p in truth.items())}
                        for label,n in counts.items()]
    result['metrics']={v:evaluate(annotations,p) for v,p in zip(VARIANTS,[first,second])} if all(counts.values()) else None
    return result


def summarize_full(plan_path,ledger,output):
    if output.exists():raise ValueError('Refusing to overwrite inspected Q03 summary')
    plan,protocol=read_plan(plan_path)
    source=json.loads(Path(plan['train_manifest_path']).read_text())
    pooled={v:{'data':[]} for v in VARIANTS};folds=[];seen=set();states={}
    paths=[Path(line) for line in ledger.read_text().splitlines()]
    # Require every completed result before calculating any aggregate score.
    if len(paths)!=6 or any(not (p/'result.json').is_file() for p in paths):raise ValueError('Need all six completed Q03 runs')
    for path in paths:
        audit,r,report,pred,ann=checked_result(path,plan_path,'q03_full')
        key=(r['fold'],r['variant'])
        if key in seen:raise ValueError('Duplicate Q03 fold/variant')
        seen.add(key);states[key]=r['initial_state_sha256']
        metrics=evaluate(ann,pred)
        if metrics!=report['metrics']:raise ValueError('Outer score changed')
        pooled[r['variant']]['data'].extend(pred['data'])
        folds.append({'fold':r['fold'],'variant':r['variant'],'metrics':metrics,'run_dir':str(path),
                      'checkpoint_sha256':r['checkpoint_sha256'],'initial_state_sha256':r['initial_state_sha256']})
    if seen!={(i,v) for i in range(3) for v in VARIANTS}:raise ValueError('Wrong comparison coverage')
    if any(states[(i,'constant')]!=states[(i,'real')] for i in range(3)):raise ValueError('Unequal starting weights')
    metrics={v:evaluate(source,pred) for v,pred in pooled.items()}
    delta=100*(metrics['real']['balanced_accuracy']-metrics['constant']['balanced_accuracy'])
    fold_gains=[100*(next(f['metrics']['balanced_accuracy'] for f in folds if f['fold']==i and f['variant']=='real')
                    -next(f['metrics']['balanced_accuracy'] for f in folds if f['fold']==i and f['variant']=='constant')) for i in range(3)]
    bootstrap=paired_game_bootstrap(source,pooled['constant'],pooled['real'],**plan['bootstrap'])
    interval=bootstrap['gain_pp_percentile_95_interval']
    with gzip.open(plan['quality_file'],'rt') as f:quality={r['id']:r for r in (json.loads(line) for line in f)}
    pred_indices={v:index_rows(p) for v,p in pooled.items()}
    conditions={
      'ball_estimated_majority_complete':lambda q:q['ball_missing']==q['ball_unknown']==0 and q['ball_estimated']>=8,
      'ball_estimated_minority_complete':lambda q:q['ball_missing']==q['ball_unknown']==0 and q['ball_estimated']<8,
      'ball_any_missing':lambda q:q['ball_missing']>0,
      'ball_all_16_visible':lambda q:q['ball_visible']==16}
    subgroups={}
    for name,eligible in conditions.items():
        selected=[r for r in source['data'] if eligible(quality[r['id']])]
        predictions=[{'data':[pred_indices[v][r['id']] for r in selected]} for v in VARIANTS]
        if selected:
            group=subset_metrics({'data':selected},*predictions)
            if group['complete_ten_classes']:
                group['paired_game_bootstrap']=paired_game_bootstrap({'data':selected},*predictions,**plan['bootstrap'])
        else:group={'samples':0,'complete_ten_classes':False,'metrics':None,'per_class':[]}
        subgroups[name]=group
    result={'complete':True,'plan_sha256':sha256(plan_path),'protocol_sha256':plan['grouped_protocol_sha256'],
            'folds':folds,'pooled_oof_metrics':metrics,'gain_pp':delta,'fold_gains_pp':fold_gains,
            'game_cluster_bootstrap':bootstrap,'quality_subgroups':subgroups,
            'predeclared_criterion_met':delta>0 and sum(g>0 for g in fold_gains)>=2 and interval is not None and interval[0]>0,
            'official_validation_used':False,'official_test_used':False,
            'automatic_feature_adoption':False,'summarizer_sha256':sha256(Path(__file__)),
            'limitations':plan['limitations']}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result[k] for k in ['gain_pp','fold_gains_pp','game_cluster_bootstrap','predeclared_criterion_met']},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--ledger',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--smoke',action='store_true');a=p.parse_args()
    (smoke_success if a.smoke else summarize_full)(a.plan.resolve(),a.ledger.resolve(),a.output.resolve())
