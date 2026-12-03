"""Independent complete G03 audit: 12 models, recovery, IDs, sklearn and game weights."""
import hashlib
import json
from pathlib import Path
import sys
import warnings
import zipfile
warnings.filterwarnings('ignore')

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'runs/graph-diagnosis-20261030/dependencies'))
import numpy as np
import torch
import yaml
from sklearn.metrics import balanced_accuracy_score,accuracy_score,f1_score,confusion_matrix
from diagnose_known_graph_layers import exact_classes,assemble
from gar_models.aggregation import configure_aggregation

OUT=ROOT/'reports/GNN/G03';BASE=ROOT/'runs/g02-results-20261029';MEAN=ROOT/'runs/g03-results-20261031';REC=ROOT/'runs/g03-recovery-results-20261031'
CELLS=['original_sum','completed_sum','original_mean','completed_mean']
COEFFICIENTS={'original_mean_vs_original_sum':[-1,0,1,0],'completed_mean_vs_original_sum':[-1,0,0,1],
              'completed_mean_vs_completed_sum':[0,-1,0,1],'interaction':[1,-1,-1,1]}


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def index(document):
    rows=document['data'];result={r['id']:r for r in rows};assert len(rows)==len(result);return result


def compare(a,b):
    assert a.keys()==b.keys()
    count=sum(a[k]['labels']['action']['label']!=b[k]['labels']['action']['label'] for k in a)
    delta=max(abs(a[k]['labels']['action']['confidence']-b[k]['labels']['action']['confidence']) for k in a)
    assert count==0 and delta<=1e-6
    return dict(label_mismatches=count,max_confidence_difference=delta,ids=len(a))


def main():
    torch.set_num_threads(1)
    plan=read(OUT/'plan-2026-10-30.json');recovery=read(OUT/'RECOVERY/plan-20261031.json');summary=read(REC/'summary.json')
    psha=sha(OUT/'plan-2026-10-30.json');rsha=sha(OUT/'RECOVERY/plan-20261031.json');bsha=sha(BASE/'plan.json')
    assert psha=='ce75dd54149a08013ca714f501e0007cc9301f106fe48f59c1a702b36d7fbade'
    assert rsha=='0491d18f7576bc3469292bdf73e1e7f6b99f6bd68e615bbd77091a4e6fa16169'
    assert summary['complete'] and summary['plan_sha256']==psha and summary['recovery_plan_sha256']==rsha
    assert not summary['official_validation_used'] and not summary['official_test_used'] and not summary['automatic_adoption']
    for files in [plan['implementation_sha256'],recovery['implementation_sha256']]:
        for name,expected in files.items():assert sha(ROOT/name)==expected,name
    for archive,expected,files in [(OUT/'plan-2026-10-30.source.zip',plan['source_archive_sha256'],plan['implementation_sha256']),
                                   (OUT/'RECOVERY/plan-20261031.source.zip',recovery['source_archive_sha256'],recovery['implementation_sha256'])]:
        assert sha(archive)==expected
        with zipfile.ZipFile(archive) as z:
            for name,digest in files.items():assert hashlib.sha256(z.read(name)).hexdigest()==digest,name
    exports=[(BASE,'export-manifest.json','g02-results.tar.gz'),(MEAN,'five-successful-export-20261031.json','five-successful-20261031.tar.gz'),
             (REC,'export-manifest-20261031.json','recovered-results-20261031.tar.gz')]
    saved_files=0
    for folder,manifest,archive in exports:
        e=read(folder/manifest);assert e['complete'] and sha(folder/archive)==e['archive_sha256']
        for name,expected in e['files'].items():assert sha(folder/name)==expected,name
        saved_files+=len(e['files'])
    source=index(read(BASE/'source-train.json'));protocol=read(BASE/'protocol.json')
    assert sha(BASE/'source-train.json')==plan['source_manifest_sha256'] and sha(BASE/'protocol.json')==plan['protocol_path_sha256']
    assert read(BASE/'source-train.json')['hf_split']=='train' and len(source)==62159
    labels=sorted({r['labels']['action']['label'] for r in source.values()});games=sorted({str(r['metadata']['game_id']) for r in source.values()})
    assert len(labels)==10 and len(games)==45
    pooled={k:{} for k in CELLS};folds=[];replays=[];scope,_,_=exact_classes();strict=[]

    def metric(truth,pred,expected):
        ids=sorted(truth);assert set(ids)==set(pred)
        y=[truth[k]['labels']['action']['label'] for k in ids];z=[pred[k]['labels']['action']['label'] for k in ids]
        assert set(z)<=set(labels)
        assert all(np.isfinite(pred[k]['labels']['action']['confidence']) and 0<=pred[k]['labels']['action']['confidence']<=1 for k in ids)
        result=dict(balanced_accuracy=balanced_accuracy_score(y,z),accuracy=accuracy_score(y,z),macro_f1=f1_score(y,z,average='macro',labels=labels))
        for k,v in result.items():assert abs(v-expected[k])<1e-12,(k,v,expected[k])
        cm=confusion_matrix(y,z,labels=labels);assert cm.tolist()==expected['confusion_matrix'] and expected['samples']==len(ids)
        for i,r in enumerate(expected['per_class']):
            n,m,c=int(cm[i].sum()),int(cm[:,i].sum()),int(cm[i,i]);assert r['label']==labels[i] and r['support']==n>0 and r['predicted']==m and r['correct']==c
            for k,v in dict(recall=c/n,precision=c/m if m else 0,f1=2*c/(n+m)).items():assert abs(v-r[k])<1e-12
        pergame={}
        for k in ids:
            g=str(truth[k]['metadata']['game_id']);a=pergame.setdefault(g,dict(samples=0,correct=0));a['samples']+=1
            a['correct']+=int(truth[k]['labels']['action']['label']==pred[k]['labels']['action']['label'])
        assert pergame==expected['per_game_counts']
        return result

    for fold in range(3):
        rows={role:index(read(BASE/f'fold-{fold}/manifests/{role}.json')) for role in ['train','valid','assessment']}
        groups={role:{str(r['metadata']['game_id']) for r in data.values()} for role,data in rows.items()}
        assert [len(groups[role]) for role in rows]==[24,6,15]
        assert all(not groups[a]&groups[b] for a,b in [('train','valid'),('train','assessment'),('valid','assessment')])
        for role in rows:
            entry=protocol['folds'][fold]['splits'][role]
            assert sha(BASE/f'fold-{fold}/manifests/{role}.json')==entry['sha256']
            assert set(rows[role])=={k for k,r in source.items() if str(r['metadata']['game_id']) in groups[role]}
            assert all(r==source[k] for k,r in rows[role].items())
        for cell in CELLS:
            variant,reduction=cell.split('_');recovered=(fold,cell)==(1,'completed_mean')
            folder=REC/'recovered' if recovered else (BASE if reduction=='sum' else MEAN)/f'fold-{fold}-{variant}'
            audit=read(folder/'manifest-audit.json');result=read(folder/'result.json');started=read(folder/'started.json')
            report=read(folder/'assessment/report.json');frozen=read(folder/'assessment/frozen-checkpoint.json');replay=read(folder/'validation-replay/replay-check.json')
            expected_plan=bsha if reduction=='sum' else psha
            assert result['complete'] and result['phase']=='full' and result['outer_assessment_performed']
            assert result['fold']==audit['fold']==started['fold']==fold and result['variant']==audit['variant']==variant
            assert result['plan_sha256']==audit['plan_sha256']==started['plan_sha256']==frozen['plan_sha256']==expected_plan
            assert result['parameters']==180510 and result['initial_state_sha256']==started['initial_state_sha256']==plan['initial_state_sha256']
            assert not result['official_validation_used'] and not result['official_test_used'] and report['inner_replay_passed']
            assert not report['official_validation_used'] and not report['official_test_used']
            for role in rows:assert audit[role]==audit['source_roles'][role]==protocol['folds'][fold]['splits'][role]
            config=yaml.safe_load((folder/'config.yaml').read_text());assert sha(folder/'config.yaml')==audit['config_sha256']
            assert config['TRAIN']==plan['training_recipe'] and config['SYSTEM']['reproducibility']['seed']==42
            reference=yaml.safe_load((ROOT/'configs/upstream_tracking.yaml').read_text());assert config['MODEL']==reference['MODEL'] and config['DATA']['inputs']==reference['DATA']['inputs']
            assert config['DATA']['common']['splits']['test']==config['DATA']['common']['splits']['valid']
            assert audit['assessment']['path'] not in (folder/'config.yaml').read_text()
            cp=folder/'selected-checkpoint.pt';cs=sha(cp)
            assert cs==result['checkpoint_sha256']==report['checkpoint_sha256']==frozen['checkpoint_sha256']==replay['checkpoint_sha256']
            assert frozen['assessment_manifest_sha256']==sha(BASE/f'fold-{fold}/manifests/assessment.json')
            state=torch.load(cp,map_location='cpu',weights_only=True);meta=state['gar_model']
            assert meta==started['model_metadata'] and meta['variant']==variant and meta['plan_sha256']==expected_plan
            assert meta['initial_state_sha256']==plan['initial_state_sha256'] and meta['role_audit_sha256']==plan['role_audit_sha256']
            assert meta['implementation_sha256']==(read(BASE/'plan.json')['implementation_sha256'] if reduction=='sum' else plan['implementation_sha256'])
            assert set(meta['classes'])==set(labels) and state['monitor']=='balanced_accuracy' and state['mode']=='max'
            assert all(torch.isfinite(v).all().item() for v in state['state_dict'].values())
            model=assemble(scope,state);configure_aggregation(model,reduction)
            assert all(layer.conv.aggr==('mean' if reduction=='mean' else 'add') for layer in model.backbone.gcn_layers)
            strict.append(dict(fold=fold,cell=cell,parameters=180510,strict_cpu_load=True,checkpoint_sha256=cs));del model
            if reduction=='mean':assert meta['aggregation']==result['aggregation']=='mean'
            else:assert meta['factory']=='opensportslib.models.base.tracking.TrackingModel'
            histfile='selected-epoch-predictions.json' if reduction=='sum' else 'historical-inner-predictions.json'
            history=index(read(folder/histfile));repeated=index(read(folder/'validation-replay/predictions.json'))
            assert history.keys()==repeated.keys()==rows['valid'].keys()
            c=compare(history,repeated);assert c['max_confidence_difference']==replay['max_confidence_difference'] and replay['passed']
            assert replay==result['replay'] and replay['epoch']==state['epoch']
            ids=sorted(history);assert abs(balanced_accuracy_score([rows['valid'][k]['labels']['action']['label'] for k in ids],[history[k]['labels']['action']['label'] for k in ids])-state['best_metric'])<=1e-6
            replays.append(dict(fold=fold,cell=cell,epoch=state['epoch'],**c))
            if recovered:
                gate=read(folder/'validation-replay/recovery-gate.json');capture=read(folder/'capture-proof.json')
                original=index(read(ROOT/'runs/g03-replay-diagnosis-20261031/predictions_valid_epoch_86.json'))
                assert state['epoch']==capture['captured_epoch']==gate['captured_epoch']==86 and gate['passed']
                assert result['recovery_plan_sha256']==meta['recovery_plan_sha256']==gate['recovery_plan_sha256']==rsha
                assert meta['recovery_implementation_sha256']==recovery['implementation_sha256']
                assert sha(folder/'historical-inner-predictions.json')==capture['historical_sha256']
                assert sha(folder/'native-buggy-checkpoint.pt')==capture['native_checkpoint_sha256']
                assert sha(ROOT/'runs/g03-replay-diagnosis-20261031/predictions_valid_epoch_86.json')==gate['original_history_sha256']==recovery['original_history_sha256']
                for name,a,b in [('new_history_vs_original',original,history),('snapshot_vs_new_history',history,repeated),('snapshot_vs_original',original,repeated)]:
                    c=compare(a,b);assert c['max_confidence_difference']==gate[name]['max_confidence_difference'] and gate[name]['passed']
                assert gate['checkpoint_sha256']==cs and gate['tolerance']==1e-6
            pred=index(read(folder/'assessment/predictions.json'));assert not pred.keys()&pooled[cell].keys()
            m=metric(rows['assessment'],pred,report['metrics']);native=next(f for f in summary['folds'] if f['fold']==fold and f['cell']==cell)
            assert native['metrics']==report['metrics'] and native['checkpoint_sha256']==cs
            pooled[cell].update(pred);folds.append(dict(fold=fold,cell=cell,metrics=m))
    combined={cell:metric(source,p,summary['pooled_oof_metrics'][cell]) for cell,p in pooled.items()}
    support=np.zeros((45,10),dtype=np.int64);correct=np.zeros((4,45,10),dtype=np.int64);gi={g:i for i,g in enumerate(games)};ci={c:i for i,c in enumerate(labels)}
    for sid,row in source.items():
        label=row['labels']['action']['label'];g,c=gi[str(row['metadata']['game_id'])],ci[label];support[g,c]+=1
        for i,cell in enumerate(CELLS):correct[i,g,c]+=int(pooled[cell][sid]['labels']['action']['label']==label)
    assert summary['class_order']==labels and summary['game_order']==games
    assert np.array_equal(support,summary['support_by_game']) and np.array_equal(correct,summary['correct_by_cell_game_class'])
    rng=np.random.default_rng(20261030);values=[];missing=0
    # Independent weighting formulation: no sampled-array sums or production helper.
    for sample in rng.integers(45,size=(10000,45)):
        weights=np.bincount(sample,minlength=45);den=weights@support
        if (den==0).any():missing+=1;continue
        values.append(100*(np.einsum('g,vgc->vc',weights,correct)/den).mean(1))
    values=np.asarray(values);assert missing==summary['whole_game_bootstrap']['incomplete_class_repeats']==0
    comparisons={}
    for name,co in COEFFICIENTS.items():
        distributions=values@co;gain=100*float(np.dot(co,[combined[k]['balanced_accuracy'] for k in CELLS]))
        gains=[100*float(np.dot(co,[next(f['metrics']['balanced_accuracy'] for f in folds if f['fold']==i and f['cell']==cell) for cell in CELLS])) for i in range(3)]
        native=summary['comparisons'][name];q95=np.quantile(distributions,[.025,.975]);q97=np.quantile(distributions,[.0125,.9875])
        assert abs(gain-native['gain_pp'])<1e-12 and np.allclose(gains,native['fold_gains_pp'],atol=1e-12,rtol=0)
        assert np.allclose(q95,native['interval_95'],atol=1e-12,rtol=0)
        candidate=name in ['original_mean_vs_original_sum','completed_mean_vs_original_sum']
        criterion=gain>0 and sum(g>0 for g in gains)>=2 and q97[0]>0 if candidate else None
        if candidate:assert np.allclose(q97,native['interval_97_5'],atol=1e-12,rtol=0) and criterion==native['criterion_met']
        comparisons[name]=dict(gain_pp=gain,fold_gains_pp=gains,interval_95=q95.tolist(),interval_97_5=q97.tolist() if candidate else None,criterion_met=bool(criterion) if candidate else None)
    paired={}
    for label in labels:
        counts=dict(both_correct=0,only_original_sum_correct=0,only_original_mean_correct=0,both_wrong=0)
        for sid,row in source.items():
            if row['labels']['action']['label']!=label:continue
            a=pooled['original_sum'][sid]['labels']['action']['label']==label;b=pooled['original_mean'][sid]['labels']['action']['label']==label
            counts['both_correct' if a and b else 'only_original_sum_correct' if a else 'only_original_mean_correct' if b else 'both_wrong']+=1
        paired[label]=counts
    proof=dict(passed=True,original_plan_sha256=psha,recovery_plan_sha256=rsha,samples=62159,games=45,classes=10,archive_files_verified=saved_files,
               models_strictly_loaded=12,strict_checkpoint_checks=strict,replay_checks=replays,pooled_sklearn_metrics=combined,folds=folds,
               comparisons=comparisons,independent_bootstrap_missing_class_draws=missing,paired_original_sum_mean=paired,
               official_validation_used=False,official_test_used=False,automatic_adoption=False,
               limitations='All G01 games are known development evidence; shared training games and adaptive research/retraining uncertainty not covered. Native replay evidence verified; strict loads use exact pinned classes on local CPU, no fresh full OOF inference.')
    (OUT/'independent-result-check-20261031.json').write_text(json.dumps(proof,indent=2))
    print(json.dumps({k:proof[k] for k in ['passed','samples','games','models_strictly_loaded','pooled_sklearn_metrics','comparisons','paired_original_sum_mean']},indent=2))


if __name__=='__main__':main()
