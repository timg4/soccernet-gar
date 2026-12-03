"""Independent local count/groupby check of native Q01 results, without fitting."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from statistics import fmean


def check(root, run):
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    plan_path=root/'reports/QUALITAET/plan-2026-10-26.json'
    plan=json.loads(plan_path.read_text())
    audit=json.loads((run/'quality-audit.json').read_text())
    result=json.loads((run/'quality-analysis.json').read_text())
    assert audit['complete'] and result['complete'] and not audit['errors']
    assert result['plan_sha256']==audit['plan_sha256']==digest(plan_path)
    assert result['audit_sha256']==digest(run/'quality-audit.json')
    assert audit['quality_file_sha256']==digest(run/'quality-by-clip.jsonl.gz')
    with gzip.open(run/'quality-by-clip.jsonl.gz','rt') as f:rows=[json.loads(line) for line in f]
    source=json.loads((root/'runs/train.json').read_text())
    truth={r['id']:r for r in source['data']}
    assert digest(root/'runs/train.json')==plan['train_manifest_sha256']
    assert len(rows)==len(truth)==plan['expected_clips']
    assert len({r['id'] for r in rows})==len(rows) and {r['id'] for r in rows}==truth.keys()
    assert len({r['game_id'] for r in rows})==plan['expected_games']
    predictions={m:{} for m in ['loss','balanced_accuracy']}
    for fold in range(3):
        for mode in predictions:
            path=root/'runs/grouped-validation'/f'fold-{fold}-{mode}'/'assessment/predictions.json'
            assert digest(path)==plan['frozen_predictions'][f'{fold}:{mode}']['prediction_sha256']
            for p in json.loads(path.read_text())['data']:
                assert p['id'] not in predictions[mode]
                predictions[mode][p['id']]=p['labels']['action']['label']
    for row in rows:
        sid=row['id'];annotation=truth[sid]
        assert row['label']==annotation['labels']['action']['label']
        assert row['game_id']==str(annotation['metadata']['game_id'])
        assert Counter(row['ball_trace'])==Counter({flag:row['ball_'+name] for flag,name in [('V','visible'),('E','estimated'),('M','missing'),('U','unknown')]})
        assert sum(row['player_'+k] for k in ['visible','estimated','missing','unknown'])==352
        assert sum(row['player_confidence'].values())==352
    for field,total in result['totals'].items():assert sum(r[field] for r in rows)==total
    checks=[]
    for exposure,variants in result['matched_associations'].items():
        for mode,expected in variants.items():
            counts=defaultdict(lambda:[0,0,0,0]) # low n, low errors, high n, high errors
            for r in rows:
                if exposure=='ball_estimated_majority_complete':
                    if r['ball_missing'] or r['ball_unknown']:continue
                    high=r['ball_estimated']>=8
                elif exposure=='players_estimated_majority_complete':
                    if r['player_missing'] or r['player_unknown']:continue
                    high=r['player_estimated']>=176
                else:high=r['ball_missing']>0
                c=counts[(r['label'],r['game_id'])];idx=2 if high else 0
                c[idx]+=1;c[idx+1]+=predictions[mode][r['id']]!=r['label']
            deltas=defaultdict(list)
            for (label,game),(nl,el,nh,eh) in counts.items():
                if min(nl,nh)>=plan['minimum_per_group_in_class_game_cell']:
                    deltas[label].append(100*(eh/nh-el/nl))
            kept={label:values for label,values in deltas.items() if len(values)>=plan['minimum_comparable_games_per_class']}
            assert sorted(kept)==expected['eligible_classes']
            actual=fmean(fmean(v) for v in kept.values()) if kept else None
            assert actual is None and expected['adjusted_error_gap_pp'] is None or abs(actual-expected['adjusted_error_gap_pp'])<1e-10
            checks.append({'exposure':exposure,'mode':mode,'gap_pp':actual,'classes':sorted(kept)})
    for group in result['visible_bin_errors']:
        chosen=[r for r in rows if (group['label']=='ALL' or r['label']==group['label'])
                and ('16' if r['ball_visible']==16 else '8-15' if r['ball_visible']>=8 else '1-7' if r['ball_visible'] else '0')==group['ball_visible_frames']]
        for mode,expected in group['metrics'].items():
            assert expected['samples']==len(chosen)
            assert expected['errors']==sum(predictions[mode][r['id']]!=r['label'] for r in chosen)
    output={'passed':True,'samples':len(rows),'games':len({r['game_id'] for r in rows}),
            'native_analysis_sha256':digest(run/'quality-analysis.json'),'plan_sha256':digest(plan_path),
            'checks':'ID/annotation alignment, all source counts, six frozen prediction hashes, six matched point estimates and 88 descriptive group error counts',
            'bootstrap_independently_recomputed':False,'matched':checks}
    destination=root/'reports/QUALITAET/independent-check.json'
    destination.write_text(json.dumps(output,indent=2))
    print(json.dumps(output,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    a=p.parse_args();check(Path(__file__).resolve().parents[1],a.run_dir)
