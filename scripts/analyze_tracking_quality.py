"""Describe train-only OOF errors by predeclared source-quality groups; no fitting."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from analyze_tracking_run import index_rows
from prepare_tracking_run import CLASSES, sha256
from prepare_grouped_validation import validate_protocol


def rate(rows, mode):
    n=len(rows)
    wrong=sum(r['predictions'][mode]!=r['label'] for r in rows)
    return {'samples':n,'errors':wrong,'error_rate':wrong/n if n else None}


def matched_difference(rows,mode,exposure,eligible,minimum_cell=20,minimum_games=10,seed=20261027,repeats=10000):
    """Equal class weights; within class, equal weights for comparable games.

    Eligibility uses input quality/support only, never prediction correctness.
    Bootstrap games, keeping all their class cells and both exposure groups.
    """
    cells=defaultdict(lambda:{False:[],True:[]})
    for row in rows:
        if eligible(row):cells[(row['label'],row['game_id'])][exposure(row)].append(row)
    candidates=[]
    for (label,game),groups in sorted(cells.items()):
        if min(len(groups[False]),len(groups[True])) < minimum_cell:continue
        low,high=rate(groups[False],mode),rate(groups[True],mode)
        candidates.append({'label':label,'game_id':game,'low':low,'high':high,
                           'error_gap_pp':100*(high['error_rate']-low['error_rate'])})
    class_counts=Counter(c['label'] for c in candidates)
    labels=sorted(c for c,n in class_counts.items() if n>=minimum_games)
    kept=[c for c in candidates if c['label'] in labels]
    by_class=[]
    for label in sorted(CLASSES):
        selected=[c for c in kept if c['label']==label]
        by_class.append({'label':label,'comparable_games':class_counts[label],
                         'included':label in labels,
                         'error_gap_pp':float(np.mean([c['error_gap_pp'] for c in selected])) if selected else None,
                         'low_samples':sum(c['low']['samples'] for c in selected),
                         'high_samples':sum(c['high']['samples'] for c in selected)})
    result={'mode':mode,'eligible_classes':labels,'excluded_classes':sorted(CLASSES-set(labels)),
            'minimum_per_group_in_class_game_cell':minimum_cell,'minimum_comparable_games_per_class':minimum_games,
            'per_class':by_class,'cells':kept,'weighting':'equal classes; within each class equal comparable games',
            'adjusted_error_gap_pp':float(np.mean([r['error_gap_pp'] for r in by_class if r['included']])) if labels else None}
    games=sorted({r['game_id'] for r in rows})
    result['games_in_source']=len(games)
    if not labels:
        result['bootstrap']={'interval':None,'reason':'No predeclared class/game support'}
        return result
    game_index={g:i for i,g in enumerate(games)}
    deltas=np.zeros((len(labels),len(games)));present=np.zeros_like(deltas)
    for i,label in enumerate(labels):
        for c in kept:
            if c['label']==label:
                j=game_index[c['game_id']];deltas[i,j]=c['error_gap_pp'];present[i,j]=1
    rng=np.random.default_rng(seed);values=[];invalid=0
    for start in range(0,repeats,256):
        sample=rng.integers(len(games),size=(min(256,repeats-start),len(games)))
        numerator=deltas[:,sample].sum(axis=2);denominator=present[:,sample].sum(axis=2)
        valid=(denominator>0).all(axis=0);invalid+=int((~valid).sum())
        values.extend((numerator[:,valid]/denominator[:,valid]).mean(axis=0).tolist())
    interval=np.quantile(values,[.025,.975]).tolist() if values and invalid/repeats<=.01 else None
    result['bootstrap']={'interval':interval,'repeats':repeats,'seed':seed,'missing_class_repeats':invalid,
                         'missing_class_fraction':invalid/repeats,
                         'scope':'descriptive game-cluster percentile interval for fixed OOF predictions; no retraining, causal adjustment or multiple-comparison correction',
                         'conditioning':'fixed eligible cells/classes; complete-class resamples only, invalid fraction reported'}
    return result


def load_predictions(protocol_path,ledger,expected_source,frozen_predictions):
    protocol=validate_protocol(protocol_path)
    if protocol['source']['sha256']!=expected_source:raise ValueError('Different OOF source')
    combined={m:{} for m in protocol['variants']};seen=set();provenance=[]
    for line in ledger.read_text().splitlines():
        run=Path(line);audit=json.loads((run/'manifest-audit.json').read_text())
        key=(audit['fold'],audit['selection_monitor'])
        if key in seen or audit['protocol_sha256']!=sha256(protocol_path):raise ValueError('Unexpected OOF run')
        seen.add(key);report=json.loads((run/'assessment/report.json').read_text())
        if not report['inner_replay_passed'] or report['official_test_used'] or report['official_validation_used']:
            raise ValueError('Invalid OOF provenance')
        if sha256(Path(report['checkpoint']))!=report['checkpoint_sha256']:raise ValueError('Changed checkpoint')
        prediction_path=run/'assessment/predictions.json'
        frozen=frozen_predictions[f"{key[0]}:{key[1]}"]
        if sha256(prediction_path)!=frozen['prediction_sha256'] or report['checkpoint_sha256']!=frozen['checkpoint_sha256']:
            raise ValueError('Previously frozen OOF predictions/checkpoint changed')
        pred=index_rows(json.loads(prediction_path.read_text()))
        assessment=protocol['folds'][key[0]]['splits']['assessment']
        expected_ids=index_rows(json.loads(Path(assessment['path']).read_text())).keys()
        if pred.keys()!=expected_ids or report['assessment_manifest_sha256']!=assessment['sha256']:
            raise ValueError('Predictions do not belong to this outer assessment fold')
        if pred.keys() & combined[key[1]].keys():raise ValueError('Overlapping OOF predictions')
        combined[key[1]].update(pred)
        provenance.append({'fold':key[0],'monitor':key[1],'prediction_sha256':sha256(prediction_path),
                           'checkpoint_sha256':report['checkpoint_sha256'],'run_dir':str(run)})
    if seen!={(i,m) for i in range(3) for m in combined}:raise ValueError('Need all six frozen OOF runs')
    return combined,provenance


def analyze(audit_path,plan_path,protocol_path,ledger,output):
    if output.exists():raise ValueError('Refusing to overwrite quality analysis')
    plan=json.loads(plan_path.read_text());audit=json.loads(audit_path.read_text())
    if sha256(Path(__file__))!=plan['script_sha256']['analyze_tracking_quality.py']:raise ValueError('Analysis code changed')
    if not audit['complete'] or audit['errors'] or audit['plan_sha256']!=sha256(plan_path):raise ValueError('Incomplete/different audit')
    if sha256(protocol_path)!=plan['oof_protocol_sha256'] or audit['source']['sha256']!=plan['train_manifest_sha256']:
        raise ValueError('Different frozen source')
    source=json.loads(Path(audit['source']['path']).read_text());truth=index_rows(source)
    quality_file=Path(audit['quality_file'])
    if sha256(quality_file)!=audit['quality_file_sha256']:raise ValueError('Quality records changed')
    with gzip.open(quality_file,'rt',encoding='utf-8') as f:rows=[json.loads(line) for line in f]
    if len(rows)!=len(truth) or {r['id'] for r in rows}!=truth.keys():raise ValueError('Incomplete/duplicate quality IDs')
    preds,provenance=load_predictions(protocol_path,ledger,audit['source']['sha256'],plan['frozen_predictions'])
    if any(p.keys()!=truth.keys() for p in preds.values()):raise ValueError('Incomplete predictions')
    for row in rows:
        annotation=truth[row['id']]
        if row['label']!=annotation['labels']['action']['label'] or row['game_id']!=str(annotation['metadata']['game_id']):
            raise ValueError('Annotation mismatch')
        row['predictions']={m:p[row['id']]['labels']['action']['label'] for m,p in preds.items()}
    modes=list(preds)
    exposures={
        'ball_estimated_majority_complete':(lambda r:r['ball_estimated']>=8,lambda r:r['ball_missing']==0 and r['ball_unknown']==0),
        'players_estimated_majority_complete':(lambda r:r['player_estimated']>=176,lambda r:r['player_missing']==0 and r['player_unknown']==0),
        'ball_any_missing':(lambda r:r['ball_missing']>0,lambda r:True),
    }
    matched={}
    for name,(exposure,eligible) in exposures.items():
        matched[name]={m:matched_difference(rows,m,exposure,eligible,
             minimum_cell=plan['minimum_per_group_in_class_game_cell'],
             minimum_games=plan['minimum_comparable_games_per_class'],
             seed=plan['bootstrap_seed'],repeats=plan['bootstrap_repeats']) for m in modes}
    def visible_bin(row):
        n=row['ball_visible'];return '16' if n==16 else '8-15' if n>=8 else '1-7' if n else '0'
    group_rows=[]
    for label in ['ALL']+sorted(CLASSES):
        subset=rows if label=='ALL' else [r for r in rows if r['label']==label]
        for group in ['16','8-15','1-7','0']:
            selected=[r for r in subset if visible_bin(r)==group]
            group_rows.append({'label':label,'ball_visible_frames':group,'games':len({r['game_id'] for r in selected}),
                               'metrics':{m:rate(selected,m) for m in modes}})
    class_quality=[]
    for label in sorted(CLASSES):
        subset=[r for r in rows if r['label']==label]
        class_quality.append({'label':label,'samples':len(subset),
            'ball_estimated_majority':sum(r['ball_estimated']>=8 for r in subset),
            'ball_any_missing':sum(r['ball_missing']>0 for r in subset),
            'players_estimated_majority':sum(r['player_estimated']>=176 for r in subset),
            'all_available_estimated_at_least_8_frames':sum(r['all_available_estimated_frames']>=8 for r in subset)})
    totals={k:sum(r[k] for r in rows) for k in ['ball_visible','ball_estimated','ball_missing','ball_unknown',
                    'player_visible','player_estimated','player_missing','player_unknown','negative_ball_height_frames']}
    result={'complete':True,'samples':len(rows),'games':len({r['game_id'] for r in rows}),
        'plan':plan,'plan_sha256':sha256(plan_path),'audit_sha256':sha256(audit_path),
        'source_manifest_sha256':audit['source']['sha256'],'totals':totals,'per_class_quality':class_quality,
        'visible_bin_errors':group_rows,'matched_associations':matched,'oof_sources':provenance,
        'limitations':['Descriptive associations, not proof of a causal quality effect or a model improvement.',
                      'Classes without predeclared class/game support are excluded from adjusted estimates.',
                      'OOF models have overlapping training data; bootstrap does not include retraining.',
                      'Quality/camera patterns may carry class information; no quality-only classifier was fitted.',
                      'All looked-at training examples and OOF results are development evidence.'],
        'official_validation_used':False,'official_test_used':False,'training_performed':False,
        'analysis_script_sha256':sha256(Path(__file__))}
    output.write_text(json.dumps(result,indent=2))
    print(json.dumps({'samples':len(rows),'games':result['games'],
        'adjusted':{name:{m:{'gap_pp':r['adjusted_error_gap_pp'],'classes':r['eligible_classes'],'interval':r['bootstrap']['interval']}
                         for m,r in variants.items()} for name,variants in matched.items()}},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit',type=Path,required=True);p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--protocol',type=Path,required=True);p.add_argument('--ledger',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();analyze(a.audit,a.plan,a.protocol,a.ledger,a.output)
