"""Independent G02 artifact, identity, replay, ten-class metric and bootstrap audit."""
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1];FOLDER=ROOT/'runs/g02-results-20261029';OUT=ROOT/'reports/GNN/G02'
PLAN_SHA='a0cc81f4d663f7528ca1795cffce7536b2aa75d0dc033dd3c5d15fb5cd47145f'


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def index(doc):
    result={r['id']:r for r in doc['data']};assert len(result)==len(doc['data']);return result


def main():
    torch.set_num_threads(1)
    assert sha(FOLDER/'plan.json')==sha(OUT/'plan-2026-10-29.json')==PLAN_SHA
    plan=read(FOLDER/'plan.json');summary=read(FOLDER/'summary.json');source=index(read(FOLDER/'source-train.json'))
    assert summary['complete'] and summary['plan_sha256']==PLAN_SHA and not summary['official_validation_used'] and not summary['official_test_used']
    assert sha(FOLDER/'source-train.json')==plan['source_manifest_sha256']
    assert sha(FOLDER/'protocol.json')==plan['protocol_path_sha256']
    assert sha(FOLDER/'role-audit.json')==plan['role_audit_sha256']
    assert sha(FOLDER/'integration.json')==plan['integration_sha256']
    assert sha(FOLDER/'source.zip')==plan['source_archive_sha256']
    with zipfile.ZipFile(FOLDER/'source.zip') as z:
        for name,expected in plan['implementation_sha256'].items():assert hashlib.sha256(z.read(name)).hexdigest()==sha(ROOT/name)==expected,name
    for native,expected in plan['role_artifacts_sha256'].items():assert sha(ROOT/'runs/gnn-role-audit-20261028'/Path(native).name)==expected
    export=read(FOLDER/'export-manifest.json');assert export['complete'] and export['plan_sha256']==PLAN_SHA
    assert sha(FOLDER/'g02-results.tar.gz')==export['archive_sha256']
    for name,expected in export['files'].items():assert sha(FOLDER/name)==expected,name
    labels=sorted({r['labels']['action']['label'] for r in source.values()});games=sorted({str(r['metadata']['game_id']) for r in source.values()})
    assert len(source)==62159 and len(games)==45 and len(labels)==10
    assert read(FOLDER/'source-train.json')['hf_split']=='train'
    pooled={v:{} for v in ['original','completed']};replays=[];folds=[];old_E01_checks=[]

    def metrics(truth,predictions,expected):
        ids=sorted(truth);assert set(ids)==set(predictions)
        y=[truth[s]['labels']['action']['label'] for s in ids];p=[predictions[s]['labels']['action']['label'] for s in ids]
        assert set(p)<=set(labels)
        values=dict(balanced_accuracy=balanced_accuracy_score(y,p),accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,average='macro',labels=labels))
        for k,v in values.items():assert abs(v-expected[k])<1e-12
        cm=confusion_matrix(y,p,labels=labels);assert cm.tolist()==expected['confusion_matrix'] and expected['samples']==len(ids)
        for i,r in enumerate(expected['per_class']):
            n,m,k=int(cm[i].sum()),int(cm[:,i].sum()),int(cm[i,i]);assert r['label']==labels[i] and r['support']==n>0 and r['predicted']==m and r['correct']==k
            for key,value in dict(recall=k/n,precision=k/m if m else 0,f1=2*k/(n+m)).items():assert abs(r[key]-value)<1e-12
        pergame={}
        for s in ids:
            game=str(truth[s]['metadata']['game_id']);c=pergame.setdefault(game,dict(samples=0,correct=0));c['samples']+=1
            c['correct']+=int(truth[s]['labels']['action']['label']==predictions[s]['labels']['action']['label'])
        assert pergame==expected['per_game_counts']
        return values

    protocol=read(FOLDER/'protocol.json')
    for fold in range(3):
        rows={role:index(read(FOLDER/f'fold-{fold}/manifests/{role}.json')) for role in ['train','valid','assessment']}
        groups={role:{str(r['metadata']['game_id']) for r in data.values()} for role,data in rows.items()}
        assert [len(groups[r]) for r in rows]==[24,6,15]
        assert not groups['train']&groups['valid'] and not groups['train']&groups['assessment'] and not groups['valid']&groups['assessment']
        for role in rows:
            path=FOLDER/f'fold-{fold}/manifests/{role}.json';entry=protocol['folds'][fold]['splits'][role]
            assert sha(path)==entry['sha256'] and set(rows[role])=={s for s,r in source.items() if str(r['metadata']['game_id']) in groups[role]}
            for sid,r in rows[role].items():assert r==source[sid]
        for variant in pooled:
            run=FOLDER/f'fold-{fold}-{variant}';audit=read(run/'manifest-audit.json');result=read(run/'result.json');started=read(run/'started.json')
            report=read(run/'assessment/report.json');frozen=read(run/'assessment/frozen-checkpoint.json');replay=read(run/'validation-replay/replay-check.json')
            config=yaml.safe_load((run/'config.yaml').read_text());state=torch.load(run/'selected-checkpoint.pt',map_location='cpu',weights_only=True)
            assert result['complete'] and result['phase']=='full' and result['outer_assessment_performed']
            assert result['fold']==audit['fold']==started['fold']==fold and result['variant']==audit['variant']==variant
            assert result['plan_sha256']==audit['plan_sha256']==started['plan_sha256']==frozen['plan_sha256']==PLAN_SHA
            assert result['parameters']==180510 and result['initial_state_sha256']==started['initial_state_sha256']==plan['initial_state_sha256']
            assert not result['official_validation_used'] and not result['official_test_used']
            assert not report['official_validation_used'] and not report['official_test_used']
            assert config['TRAIN']==plan['training_recipe'] and config['DATA']['common']['splits']['test']==config['DATA']['common']['splits']['valid']
            assert audit['assessment']['path'] not in (run/'config.yaml').read_text() and sha(run/'config.yaml')==audit['config_sha256']
            for role in rows:
                entry=protocol['folds'][fold]['splits'][role];assert audit[role]==audit['source_roles'][role]==entry
            cp_sha=sha(run/'selected-checkpoint.pt');assert cp_sha==result['checkpoint_sha256']==frozen['checkpoint_sha256']==report['checkpoint_sha256']==replay['checkpoint_sha256']
            assert frozen['assessment_manifest_sha256']==sha(FOLDER/f'fold-{fold}/manifests/assessment.json') and report['inner_replay_passed']
            meta=state['gar_model'];assert meta==started['model_metadata']
            assert meta['factory']=='opensportslib.models.base.tracking.TrackingModel' and meta['data_factory']=='gar_models.role_dataset.RoleTrackingDataset'
            assert meta['variant']==variant and meta['plan_sha256']==PLAN_SHA and meta['role_audit_sha256']==plan['role_audit_sha256']
            assert meta['implementation_sha256']==plan['implementation_sha256'] and meta['initial_state_sha256']==plan['initial_state_sha256'] and set(meta['classes'])==set(labels)
            assert state['monitor']=='balanced_accuracy' and state['mode']=='max' and all(torch.isfinite(t).all().item() for t in state['state_dict'].values())
            assert tuple(state['state_dict']['backbone.node_encoder.weight'].shape)==(64,8)
            selected_config=yaml.safe_load((run/'checkpoint-config.yaml').read_text());assert selected_config['DATA']['common']['classes']==meta['classes']
            previous=index(read(run/'selected-epoch-predictions.json'));repeated=index(read(run/'validation-replay/predictions.json'))
            assert previous.keys()==repeated.keys()==rows['valid'].keys()
            mismatch=sum(previous[s]['labels']['action']['label']!=repeated[s]['labels']['action']['label'] for s in previous)
            delta=max(abs(previous[s]['labels']['action']['confidence']-repeated[s]['labels']['action']['confidence']) for s in previous)
            assert mismatch==replay['label_mismatches']==0 and delta==replay['max_confidence_difference']<=1e-6 and replay['passed']
            assert replay['epoch']==state['epoch'] and result['replay']==replay
            valtruth=[rows['valid'][s]['labels']['action']['label'] for s in sorted(previous)]
            valpred=[previous[s]['labels']['action']['label'] for s in sorted(previous)]
            assert abs(balanced_accuracy_score(valtruth,valpred)-float(state['best_metric']))<=1e-6
            pred=index(read(run/'assessment/predictions.json'));assert pred.keys()==rows['assessment'].keys() and not pred.keys()&pooled[variant].keys()
            m=metrics(rows['assessment'],pred,report['metrics']);native=next(r for r in summary['folds'] if r['fold']==fold and r['variant']==variant)
            assert native['metrics']==report['metrics'];pooled[variant].update(pred);folds.append(dict(fold=fold,variant=variant,metrics=m))
            replays.append(dict(fold=fold,variant=variant,selected_epoch=state['epoch'],label_mismatches=mismatch,max_confidence_difference=delta,
                                checkpoint_sha256=cp_sha,validation_clips=len(repeated)))
            cpucheck=next(c for c in read(FOLDER/'checkpoint-checks.json') if c['fold']==fold and c['variant']==variant)
            assert cpucheck['strict_cpu_load'] and cpucheck['checkpoint_sha256']==cp_sha and cpucheck['epoch']==state['epoch']
            if variant=='original':
                old=index(read(ROOT/f'runs/r01-results-20261029/fold-{fold}-E01/assessment/predictions.json'));assert old.keys()==pred.keys()
                old_E01_checks.append(dict(fold=fold,label_mismatches=sum(old[s]['labels']['action']['label']!=pred[s]['labels']['action']['label'] for s in old),
                    max_confidence_difference=max(abs(old[s]['labels']['action']['confidence']-pred[s]['labels']['action']['confidence']) for s in old)))
    pooled_metrics={v:metrics(source,p,summary['pooled_oof_metrics'][v]) for v,p in pooled.items()}
    support=np.zeros((45,10),dtype=np.int64);difference=np.zeros_like(support);gi={g:i for i,g in enumerate(games)};ci={c:i for i,c in enumerate(labels)}
    for sid,r in source.items():
        label=r['labels']['action']['label'];g,c=gi[str(r['metadata']['game_id'])],ci[label];support[g,c]+=1
        difference[g,c]+=int(pooled['completed'][sid]['labels']['action']['label']==label)-int(pooled['original'][sid]['labels']['action']['label']==label)
    rng=np.random.default_rng(plan['bootstrap']['seed']);values=[];missing=0
    for draws in rng.integers(45,size=(plan['bootstrap']['repeats'],45)):
        weights=np.bincount(draws,minlength=45);den=weights@support
        if (den==0).any():missing+=1;continue
        values.append(100*np.mean((weights@difference)/den))
    interval=np.quantile(values,[.025,.975]).tolist();assert np.allclose(interval,summary['game_cluster_bootstrap']['gain_pp_percentile_95_interval'],atol=1e-12,rtol=0)
    assert missing==summary['game_cluster_bootstrap']['incomplete_class_repeats']==0
    gains=[]
    for fold in range(3):
        m={r['variant']:r['metrics']['balanced_accuracy'] for r in folds if r['fold']==fold};gains.append(100*(m['completed']-m['original']))
    gain=100*(pooled_metrics['completed']['balanced_accuracy']-pooled_metrics['original']['balanced_accuracy'])
    assert abs(gain-summary['gain_pp'])<1e-12 and np.allclose(gains,summary['fold_gains_pp'],atol=1e-12,rtol=0)
    criterion=gain>0 and sum(g>0 for g in gains)>=2 and interval[0]>0;assert criterion==summary['predeclared_criterion_met']
    proof=dict(passed=True,plan_sha256=PLAN_SHA,samples=62159,games=45,classes=10,implementation_files=len(plan['implementation_sha256']),
               archive_files=len(export['files']),folds=folds,pooled_sklearn_metrics=pooled_metrics,fold_gains_pp=gains,gain_pp=gain,
               independent_game_bootstrap_interval=interval,criterion_met=criterion,replay_checks=replays,original_control_vs_previous_E01=old_E01_checks,
               all_six_cpu_strict_loads_verified=True,official_validation_used=False,official_test_used=False,
               limitations='Saved native replay evidence and actual CPU strict-load evidence checked; no fresh full local inference. G01 remains development evidence.')
    (OUT/'independent-result-check.json').write_text(json.dumps(proof,indent=2),encoding='utf-8')
    print(json.dumps({k:proof[k] for k in ['passed','samples','games','pooled_sklearn_metrics','gain_pp','fold_gains_pp','independent_game_bootstrap_interval','criterion_met','original_control_vs_previous_E01']},indent=2))


if __name__=='__main__':main()
