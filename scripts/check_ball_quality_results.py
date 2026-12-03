"""Independent Q03 artifact, metric, inner replay and bootstrap verification."""
from collections import Counter,defaultdict
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from sklearn.metrics import balanced_accuracy_score,f1_score,accuracy_score,confusion_matrix
import torch
import yaml


def check(folder):
    root=Path(__file__).resolve().parents[1];out=root/'reports/BALLFLAGS'
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    plan_path=out/'plan-2026-10-26-r2.json';plan=json.loads(plan_path.read_text())
    assert digest(plan_path)=='13baa2465763890b98de143c240d48919977026a84db8d7827f3319e33ed1d3d'
    assert digest(folder/'plan.json')==digest(plan_path)
    snapshot=json.loads((out/'source-snapshot.json').read_text())
    assert digest(out/'q03-r2-source.zip')==snapshot['snapshot_sha256']
    with zipfile.ZipFile(out/'q03-r2-source.zip') as z:
        for path,expected in plan['implementation_sha256'].items():
            assert hashlib.sha256(z.read(path)).hexdigest()==expected
            assert digest(root/path)==expected
    for filename in ['export-manifest.json','replay-export-manifest.json']:
        m=json.loads((folder/filename).read_text())
        for name,expected in m['files'].items():assert digest(folder/name)==expected,name
    source=json.loads((root/'runs/train.json').read_text())
    assert digest(root/'runs/train.json')==plan['train_manifest_sha256']
    truth={r['id']:r for r in source['data']};assert len(truth)==len(source['data'])==62159
    summary=json.loads((folder/'summary.json').read_text());assert summary['complete']
    assert summary['plan_sha256']==digest(plan_path)
    classes=sorted(summary['pooled_oof_metrics']['constant']['classes'])
    pooled={v:{} for v in ['constant','real']};states={};proofs=[]
    for fold in range(3):
        split_paths={role:root/f'runs/grouped-validation/protocol/fold-{fold}/{role}/{role}.json' for role in ['train','valid','assessment']}
        rows={role:json.loads(path.read_text())['data'] for role,path in split_paths.items()}
        groups={role:{str(r['metadata']['game_id']) for r in data} for role,data in rows.items()}
        assert not groups['train'] & groups['valid'] and not groups['train'] & groups['assessment'] and not groups['valid'] & groups['assessment']
        for variant in pooled:
            path=folder/f'fold-{fold}-{variant}'
            audit=json.loads((path/'manifest-audit.json').read_text());result=json.loads((path/'result.json').read_text())
            config=yaml.safe_load((path/'config.yaml').read_text());started=json.loads((path/'training-started.json').read_text())
            for role,p in split_paths.items():
                assert digest(p)==audit[role]['sha256']==audit['source_roles'][role]['sha256']
                assert {r['id'] for r in rows[role]}=={r['id'] for r in source['data'] if str(r['metadata']['game_id']) in groups[role]}
            assert audit['phase']==result['phase']=='q03_full' and result['complete']
            assert result['variant']==variant and result['fold']==fold
            assert config['DATA']['common']['splits']['test']==config['DATA']['common']['splits']['valid']
            assert audit['assessment']['path'] not in (path/'config.yaml').read_text()
            assert config['DATA']['inputs']['tracking']['params']['objects']['feature_dim']==8
            assert config['TRAIN']==plan['training_recipe']
            assert result['parameters']==180766 and not result['official_validation_used'] and not result['official_test_used']
            state=torch.load(path/'selected-checkpoint.pt',map_location='cpu',weights_only=True)
            assert digest(path/'selected-checkpoint.pt')==result['checkpoint_sha256']
            assert state['gar_model']==started['model_metadata']
            assert state['gar_model']['variant']==variant and state['gar_model']['plan_sha256']==digest(plan_path)
            assert state['gar_model']['feature_order']=='VEMU' and set(state['gar_model']['classes'])==set(classes)
            assert state['gar_model']['implementation_sha256']==plan['implementation_sha256']
            assert state['state_dict']['reference.backbone.node_encoder.weight'].shape==(64,12)
            assert state['monitor']=='balanced_accuracy'
            assert all(torch.isfinite(v).all().item() for v in state['state_dict'].values())
            predictions=json.loads((path/'assessment/predictions.json').read_text())['data']
            indexed={r['id']:r for r in predictions}
            assert len(indexed)==len(predictions) and indexed.keys()=={r['id'] for r in rows['assessment']}
            assert not indexed.keys() & pooled[variant].keys();pooled[variant].update(indexed)
            report=json.loads((path/'assessment/report.json').read_text())
            assert report['checkpoint_sha256']==result['checkpoint_sha256'] and report['inner_replay_passed']
            y=[truth[r['id']]['labels']['action']['label'] for r in predictions]
            p=[r['labels']['action']['label'] for r in predictions]
            for key,value in {'balanced_accuracy':balanced_accuracy_score(y,p),'macro_f1':f1_score(y,p,average='macro'),'accuracy':accuracy_score(y,p)}.items():
                assert abs(value-report['metrics'][key])<1e-12
            historical={r['id']:r for r in json.loads((path/'validation-replay/historical.json').read_text())['data']}
            replay={r['id']:r for r in json.loads((path/'validation-replay/predictions.json').read_text())['data']}
            assert historical.keys()==replay.keys()=={r['id'] for r in rows['valid']}
            mismatches=sum(historical[sid]['labels']['action']['label']!=replay[sid]['labels']['action']['label'] for sid in historical)
            max_delta=max(abs(historical[sid]['labels']['action']['confidence']-replay[sid]['labels']['action']['confidence']) for sid in historical)
            replay_report=json.loads((path/'validation-replay/replay-check.json').read_text())
            assert mismatches==replay_report['label_mismatches']==0 and max_delta==replay_report['max_confidence_difference']<=1e-6
            states[(fold,variant)]=result['initial_state_sha256']
            proofs.append({'fold':fold,'variant':variant,'inner_clips':len(replay),'label_mismatches':mismatches,'max_confidence_difference':max_delta,'checkpoint_epoch':state['epoch']})
    assert all(p.keys()==truth.keys() for p in pooled.values())
    assert all(states[(i,'constant')]==states[(i,'real')] for i in range(3))
    ids=sorted(truth);labels=[truth[sid]['labels']['action']['label'] for sid in ids]
    independent={}
    for variant,indexed in pooled.items():
        p=[indexed[sid]['labels']['action']['label'] for sid in ids]
        m={'balanced_accuracy':balanced_accuracy_score(labels,p),'macro_f1':f1_score(labels,p,average='macro'),'accuracy':accuracy_score(labels,p)}
        expected=summary['pooled_oof_metrics'][variant]
        for key,value in m.items():assert abs(value-expected[key])<1e-12
        cm=confusion_matrix(labels,p,labels=classes)
        for i,c in enumerate(expected['per_class']):assert c['label']==classes[i] and c['correct']==cm[i,i] and c['support']==cm[i].sum()
        independent[variant]=m
    # Independent weighting implementation: resampled game multiplicities
    # multiply game/class counts, rather than indexing the native 3-D arrays.
    games=sorted({str(r['metadata']['game_id']) for r in truth.values()});gi={g:i for i,g in enumerate(games)};ci={c:i for i,c in enumerate(classes)}
    support=np.zeros((len(games),len(classes)),dtype=np.int64);difference=np.zeros_like(support)
    for sid,r in truth.items():
        g=gi[str(r['metadata']['game_id'])];c=ci[r['labels']['action']['label']];support[g,c]+=1
        difference[g,c]+=int(pooled['real'][sid]['labels']['action']['label']==r['labels']['action']['label'])-int(pooled['constant'][sid]['labels']['action']['label']==r['labels']['action']['label'])
    rng=np.random.default_rng(plan['bootstrap']['seed']);values=[];missing=0
    for indices in rng.integers(len(games),size=(plan['bootstrap']['repeats'],len(games))):
        weights=np.bincount(indices,minlength=len(games));denominator=weights@support
        if (denominator==0).any():missing+=1;continue
        values.append(100*np.mean((weights@difference)/denominator))
    interval=np.quantile(values,[.025,.975]).tolist()
    assert np.allclose(interval,summary['game_cluster_bootstrap']['gain_pp_percentile_95_interval'],atol=1e-12,rtol=0)
    assert missing==summary['game_cluster_bootstrap']['incomplete_class_repeats']==0
    with gzip.open(root/'runs/quality-1881788/quality-by-clip.jsonl.gz','rt') as f:quality={r['id']:r for r in (json.loads(line) for line in f)}
    conditions={'ball_estimated_majority_complete':lambda q:q['ball_missing']==q['ball_unknown']==0 and q['ball_estimated']>=8,
                'ball_estimated_minority_complete':lambda q:q['ball_missing']==q['ball_unknown']==0 and q['ball_estimated']<8,
                'ball_any_missing':lambda q:q['ball_missing']>0,'ball_all_16_visible':lambda q:q['ball_visible']==16}
    for name,condition in conditions.items():
        selected=[sid for sid in ids if condition(quality[sid])];expected=summary['quality_subgroups'][name]
        counts=Counter(truth[sid]['labels']['action']['label'] for sid in selected)
        assert len(selected)==expected['samples']
        assert {c:counts[c] for c in classes}==expected['class_support']
        for row in expected['per_class']:
            for variant in pooled:
                correct=sum(truth[s]['labels']['action']['label']==row['label'] and pooled[variant][s]['labels']['action']['label']==row['label'] for s in selected)
                assert correct==row[variant+'_correct']
        if len(counts)==10:
            for v in pooled:
                assert abs(balanced_accuracy_score([truth[s]['labels']['action']['label'] for s in selected],[pooled[v][s]['labels']['action']['label'] for s in selected])-expected['metrics'][v]['balanced_accuracy'])<1e-12
        else:assert expected['metrics'] is None
    clips=json.loads((folder/'inspection-clips.json').read_text());selection=[]
    for category in ['gain','harm','control']:
        candidates=[]
        for sid in ids:
            label=truth[sid]['labels']['action']['label'];q=quality[sid]
            if label not in ['PASS','PLAYER SUCCESSFUL TACKLE']:continue
            a=pooled['constant'][sid]['labels']['action']['label']==label;b=pooled['real'][sid]['labels']['action']['label']==label
            eligible=q['ball_missing']==q['ball_unknown']==0 and q['ball_estimated']>=8
            if (category=='gain' and eligible and not a and b) or (category=='harm' and eligible and a and not b) or (category=='control' and q['ball_visible']==16 and a and b):candidates.append(sid)
        chosen=min(candidates,key=lambda s:hashlib.sha256(('20261030'+s).encode()).hexdigest()) if candidates else None
        recorded=next(r for r in clips['selection'] if r['category']==category)
        assert chosen==recorded['selected'] and len(candidates)==recorded['candidate_count'];selection.append(recorded)
    result={'passed':True,'samples':len(ids),'games':len(games),'plan_sha256':digest(plan_path),
            'native_summary_sha256':digest(folder/'summary.json'),'pooled_sklearn_metrics':independent,
            'bootstrap_independently_recomputed':True,'bootstrap_interval':interval,'replay_checks':proofs,
            'independently_verified_inspection_selection':selection,
            'checks':'Native/archive/source/checkpoint hashes; strict checkpoint factory/variant/class metadata; all OOF IDs and game roles; raw inner historical/replayed predictions; ten-class sklearn metrics/counts; independent game-bootstrap weighting; quality-subgroup support and metrics; predeclared diagnostic IDs.'}
    (out/'independent-check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    check(p.parse_args().run_dir.resolve())
