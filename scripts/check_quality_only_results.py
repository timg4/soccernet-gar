"""Independently verify exported Q02 predictions, metrics and all six model replays."""
import argparse
import gzip
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import balanced_accuracy_score,f1_score,accuracy_score,confusion_matrix

from prepare_tracking_run import sha256


def check(run):
    root=Path(__file__).resolve().parents[1]
    plan_path=root/'reports/QUALITAET_ONLY/plan-2026-10-26.json'
    plan=json.loads(plan_path.read_text());summary=json.loads((run/'summary.json').read_text())
    assert summary['complete'] and not summary['gpu_used']
    assert summary['plan_sha256']==sha256(plan_path)
    protocol=root/'runs/grouped-validation/protocol/protocol.json'
    assert sha256(protocol)==plan['protocol_sha256']
    source_path=root/'runs/train.json';assert sha256(source_path)==plan['train_manifest_sha256']
    source=json.loads(source_path.read_text());truth={r['id']:r for r in source['data']}
    qpath=root/'runs/quality-1881788/quality-by-clip.jsonl.gz'
    assert sha256(qpath)==plan['quality_file_sha256']
    with gzip.open(qpath,'rt') as f:quality={r['id']:r for r in (json.loads(line) for line in f)}
    assert quality.keys()==truth.keys()
    checked=[]
    for view in plan['feature_views']:
        pooled=json.loads((run/view/'oof-predictions.json').read_text())['data']
        predictions={p['id']:p['labels']['action']['label'] for p in pooled}
        assert len(pooled)==len(predictions)==len(truth) and predictions.keys()==truth.keys()
        ids=sorted(truth);y=[truth[sid]['labels']['action']['label'] for sid in ids];p=[predictions[sid] for sid in ids]
        expected=summary['pooled_oof_metrics'][view]
        actual={'balanced_accuracy':balanced_accuracy_score(y,p),'macro_f1':f1_score(y,p,average='macro'),
                'accuracy':accuracy_score(y,p)}
        for name,value in actual.items():assert abs(value-expected[name])<1e-12
        classes=expected['classes'];cm=confusion_matrix(y,p,labels=classes)
        for i,row in enumerate(expected['per_class']):
            assert row['label']==classes[i] and row['support']==cm[i].sum() and row['correct']==cm[i,i]
        seen=set()
        for fold in range(3):
            folder=run/view/f'fold-{fold}'
            report=json.loads((folder/'report.json').read_text())
            paths={role:root/f'runs/grouped-validation/protocol/fold-{fold}/{role}/{role}.json'
                   for role in ['train','valid','assessment']}
            manifests={role:json.loads(path.read_text())['data'] for role,path in paths.items()}
            games={role:{str(r['metadata']['game_id']) for r in rows} for role,rows in manifests.items()}
            assert not games['train'] & games['assessment'] and not games['valid'] & games['assessment']
            assert not games['train'] & games['valid']
            assert sha256(paths['train'])==report['train_manifest_sha256']
            assert sha256(paths['assessment'])==report['assessment_manifest_sha256']
            assert report['inner_selection_clips_used']==0
            assert sha256(folder/'model.joblib')==report['model_sha256']
            assert sha256(folder/'predictions.json')==report['prediction_sha256']
            fold_predictions=json.loads((folder/'predictions.json').read_text())['data']
            expected_ids={r['id'] for r in manifests['assessment']}
            assert {p['id'] for p in fold_predictions}==expected_ids and not seen & expected_ids
            seen|=expected_ids
            # Independently assemble the explicit numeric quality inputs.
            features=[]
            for prediction in fold_predictions:
                r=quality[prediction['id']]
                values=np.eye(4)[['VEMU'.index(c) for c in r['ball_trace']]].reshape(-1).tolist()
                if view=='ball_and_player_quality':
                    values += [n/22 for n in r['player_visible_trace']]
                    values += [r['player_'+s]/352 for s in ['visible','estimated','missing','unknown']]
                    values += [r['player_confidence'].get(s,0)/352 for s in ['LOW','MEDIUM','HIGH','UNKNOWN','MISSING_COORDINATE']]
                features.append(values)
            model=joblib.load(folder/'model.joblib')
            for name,value in plan['classifier'].items():assert model.get_params()[name]==value
            assert model.n_iter_==100
            probs=model.predict_proba(np.asarray(features,dtype=np.float64))
            reloaded=model.classes_[probs.argmax(axis=1)]
            native=np.array([p['labels']['action']['label'] for p in fold_predictions])
            assert np.array_equal(native,reloaded)
            assert np.allclose(probs.max(axis=1),[p['labels']['action']['confidence'] for p in fold_predictions],atol=1e-12,rtol=1e-12)
            assert all(predictions[p['id']]==p['labels']['action']['label'] for p in fold_predictions)
            fy=[truth[p['id']]['labels']['action']['label'] for p in fold_predictions]
            assert abs(balanced_accuracy_score(fy,native)-report['metrics']['balanced_accuracy'])<1e-12
        assert seen==truth.keys()
        checked.append({'view':view,'metrics':actual,'all_three_local_model_replays_passed':True})
    result={'passed':True,'samples':len(truth),'games':len({str(r['metadata']['game_id']) for r in truth.values()}),
            'plan_sha256':sha256(plan_path),'native_summary_sha256':sha256(run/'summary.json'),'views':checked,
            'checks':'Exact OOF ID/partition coverage, six model/prediction hashes, fixed classifier parameters, independent sklearn scores and ten-class counts, all six local Linux-to-Windows probability replays within 1e-12.',
            'bootstrap_independently_recomputed':False}
    (root/'reports/QUALITAET_ONLY/independent-check.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    check(p.parse_args().run_dir.resolve())
