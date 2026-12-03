"""Q02: frozen CPU classifiers of source quality only, using G01 train games."""
from __future__ import annotations
import argparse
import gzip
import json
from pathlib import Path
import time

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

from analyze_tracking_run import evaluate, index_rows
from prepare_tracking_run import CLASSES, sha256
from prepare_grouped_validation import validate_protocol
from summarize_grouped_validation import paired_game_bootstrap


def feature_vector(row, view):
    """Explicit allowlist: no coordinates, IDs, class, game or predictions."""
    if view not in ('ball_only','ball_and_player_quality'):
        raise ValueError('Unknown quality view')
    trace=row['ball_trace']
    if len(trace)!=16 or set(trace)-set('VEMU'):
        raise ValueError('Invalid native ball quality trace')
    values=[float(flag==state) for flag in trace for state in 'VEMU']
    names=[f'ball_frame_{i:02d}_{state}' for i in range(16) for state in 'VEMU']
    if view=='ball_and_player_quality':
        visible=row['player_visible_trace']
        if len(visible)!=16 or any(n<0 or n>22 for n in visible):
            raise ValueError('Invalid player visible counts')
        values.extend(n/22 for n in visible)
        names.extend(f'player_visible_fraction_frame_{i:02d}' for i in range(16))
        for status in ('visible','estimated','missing','unknown'):
            values.append(row['player_'+status]/352);names.append('player_fraction_'+status)
        for confidence in ('LOW','MEDIUM','HIGH','UNKNOWN','MISSING_COORDINATE'):
            values.append(row['player_confidence'].get(confidence,0)/352)
            names.append('player_confidence_fraction_'+confidence)
    array=np.array(values,dtype=np.float64)
    if not np.isfinite(array).all() or (array<0).any() or (array>1).any():
        raise ValueError('Invalid quality feature range')
    return array,names


def split_indices(fold, ids):
    """Use the exact 24 training games; do not train on inner selection games."""
    indices={sid:i for i,sid in enumerate(ids)}
    roles={role:index_rows(json.loads(Path(report['path']).read_text()))
           for role,report in fold['splits'].items()}
    if any(set(rows)-indices.keys() for rows in roles.values()):
        raise ValueError('Unknown split IDs')
    games={role:{str(row['metadata']['game_id']) for row in rows.values()}
           for role,rows in roles.items()}
    for first,second in [('train','valid'),('train','assessment'),('valid','assessment')]:
        if roles[first].keys() & roles[second].keys() or games[first] & games[second]:
            raise ValueError('Shared games or IDs')
    return {role:np.array([indices[sid] for sid in rows],dtype=int) for role,rows in roles.items()}


def prediction_document(ids, labels, confidence=None):
    data=[]
    for i,(sid,label) in enumerate(zip(ids,labels,strict=True)):
        action={'label':str(label)}
        if confidence is not None:action['confidence']=float(confidence[i])
        data.append({'id':sid,'labels':{'action':action}})
    return {'version':'2.0','task':'action_classification','metadata':{'type':'predictions'},'data':data}


def run(plan_path, output):
    if output.exists() and any(output.iterdir()):raise ValueError('Need a new run directory')
    plan=json.loads(plan_path.read_text())
    scripts=Path(__file__).resolve().parent
    for name,digest in plan['script_sha256'].items():
        if sha256(scripts/name)!=digest:raise ValueError('Frozen code changed: '+name)
    if sklearn.__version__!=plan['sklearn_version']:raise ValueError('Unexpected sklearn version')
    protocol_path=Path(plan['protocol_path'])
    if sha256(protocol_path)!=plan['protocol_sha256']:raise ValueError('Changed game protocol')
    protocol=validate_protocol(protocol_path)
    if protocol['source']['sha256']!=plan['train_manifest_sha256']:raise ValueError('Changed training source')
    source=json.loads(Path(protocol['source']['path']).read_text());truth=index_rows(source)
    quality_path=Path(plan['quality_file'])
    if sha256(quality_path)!=plan['quality_file_sha256']:raise ValueError('Changed quality records')
    with gzip.open(quality_path,'rt') as f:rows=[json.loads(line) for line in f]
    ids=[r['id'] for r in rows]
    if len(ids)!=len(set(ids)) or set(ids)!=truth.keys():raise ValueError('Incomplete/duplicate quality IDs')
    for r in rows:
        annotation=truth[r['id']]
        if r['label']!=annotation['labels']['action']['label'] or r['game_id']!=str(annotation['metadata']['game_id']):
            raise ValueError('Different quality/source annotation')
    labels=np.array([truth[sid]['labels']['action']['label'] for sid in ids])
    output.mkdir(parents=True,exist_ok=True)
    pooled={};fold_reports=[]
    for view in plan['feature_views']:
        vectors=[feature_vector(r,view)[0] for r in rows]
        x=np.stack(vectors);names=feature_vector(rows[0],view)[1]
        if x.shape!=(len(rows),len(names)):raise ValueError('Invalid feature shape')
        predictions={'data':[]}
        for fold in protocol['folds']:
            indices=split_indices(fold,ids);train=indices['train'];assess=indices['assessment']
            if set(labels[train])!=CLASSES:raise ValueError('Training lacks classes')
            model=HistGradientBoostingClassifier(**plan['classifier'])
            start=time.monotonic();model.fit(x[train],labels[train])
            if model.n_iter_!=plan['classifier']['max_iter']:raise ValueError('Unexpected early stopping')
            probs=model.predict_proba(x[assess]);guesses=model.classes_[probs.argmax(axis=1)]
            selected_ids=[ids[i] for i in assess]
            pred=prediction_document(selected_ids,guesses,probs.max(axis=1))
            dest=output/view/f"fold-{fold['fold']}";dest.mkdir(parents=True)
            model_path=dest/'model.joblib';joblib.dump(model,model_path,compress=3)
            replay=joblib.load(model_path).predict_proba(x[assess])
            if not np.array_equal(replay,probs):raise ValueError('Saved classifier replay differs')
            (dest/'predictions.json').write_text(json.dumps(pred))
            annotations={'data':[truth[sid] for sid in selected_ids]}
            metrics=evaluate(annotations,pred)
            report={'fold':fold['fold'],'view':view,'features':names,'feature_count':x.shape[1],
                    'train_manifest_sha256':fold['splits']['train']['sha256'],
                    'assessment_manifest_sha256':fold['splits']['assessment']['sha256'],
                    'train_clips':len(train),'assessment_clips':len(assess),'inner_selection_clips_used':0,
                    'model_sha256':sha256(model_path),'prediction_sha256':sha256(dest/'predictions.json'),
                    'saved_model_probability_replay_exact':True,'metrics':metrics,
                    'elapsed_seconds':time.monotonic()-start}
            (dest/'report.json').write_text(json.dumps(report,indent=2))
            fold_reports.append(report);predictions['data'].extend(pred['data'])
            print(f"Completed frozen quality-only fit: {view}, fold {fold['fold']}",flush=True)
        pooled[view]=predictions
        (output/view/'oof-predictions.json').write_text(json.dumps(predictions))
    constant=prediction_document(ids,['PASS']*len(ids))
    (output/'constant-pass-predictions.json').write_text(json.dumps(constant))
    metrics={view:evaluate(source,pred) for view,pred in pooled.items()}
    intervals={view:paired_game_bootstrap(source,constant,pred,**plan['bootstrap']) for view,pred in pooled.items()}
    # Constant PASS has exactly 10% ten-class BA in every complete resample.
    for interval in intervals.values():
        delta=interval['gain_pp_percentile_95_interval']
        interval['balanced_accuracy_percentile_95_interval']=[10+v for v in delta] if delta else None
    difference=paired_game_bootstrap(source,pooled['ball_only'],pooled['ball_and_player_quality'],**plan['bootstrap'])
    summary={'complete':True,'plan_sha256':sha256(plan_path),'protocol_sha256':sha256(protocol_path),
             'quality_file_sha256':sha256(quality_path),'samples':len(ids),'games':protocol['source']['game_count'],
             'sklearn_version':sklearn.__version__,'classifier':plan['classifier'],'folds':fold_reports,
             'pooled_oof_metrics':metrics,'constant_pass':evaluate(source,constant),
             'bootstrap':intervals,'ball_and_player_minus_ball_bootstrap':difference,
             'official_validation_used':False,'official_test_used':False,'gpu_used':False,
             'model_selection_or_hyperparameter_search':False,
             'limitations':['Flags can encode class, camera, ball flight or occlusion cues; these are not separated.',
                            'Predictive information does not prove leakage, causal tracking errors or useful feature fusion.',
                            'Classifier capacity is fixed; low performance would not prove absence of useful flag information.',
                            'Previously inspected G01 folds are development evidence, not untouched final test.',
                            'Game bootstrap uses fixed predictions and overlapping-training OOF models; no retraining.']}
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({view:{k:m[k] for k in ['balanced_accuracy','macro_f1','accuracy']}
                      for view,m in metrics.items()},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();run(a.plan.resolve(),a.output_dir.resolve())
