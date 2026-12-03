"""Second implementation: audit D09 from bound raw vectors and saved decisions."""
from pathlib import Path
import json,hashlib
import numpy as np
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,balanced_accuracy_score,accuracy_score,f1_score
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'reports/GNN/DIAGNOSE_2026-11-09'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    plan=read(D/'plan.json');r=read(D/'results.json');classes=r['classes'];t=classes.index('PLAYER SUCCESSFUL TACKLE')
    assert r['complete'] and sha(D/'plan.json')==r['plan_sha256'] and sha(D/'decisions.npz')==r['decisions_sha256']
    for n,h in plan['inputs'].items():assert sha(ROOT/n)==h,n
    with np.load(D/'decisions.npz',allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
    ids=a['ids'].tolist();lookup={s:i for i,s in enumerate(ids)};y=a['truth'];gs=a['game_ids'];assert len(ids)==len(set(ids))==62159 and len(set(gs))==45 and a['classes'].tolist()==classes
    source=read(ROOT/'runs/g04-results-20261031/source-train.json')['data'];truth={q['id']:q for q in source}
    assert set(ids)==set(truth) and y.tolist()==[classes.index(truth[s]['labels']['action']['label']) for s in ids]
    assert gs.tolist()==[str(truth[s]['metadata']['game_id']) for s in ids]
    p04=read(ROOT/'runs/g04-results-20261031/plan.json');foldmask=[]
    for f in range(3):
        rows=read(ROOT/f'runs/g04-results-20261031/fold-{f}/manifests/assessment.json')['data'];s={q['id'] for q in rows};foldmask.append(np.array([i in s for i in ids]))
    assert np.stack(foldmask).sum(0).tolist()==[1]*62159
    classrows=0;decompositions=0
    for seed in [42,43,44]:
        sr=r['seeds'][str(seed)];allp={m:a[f's{seed}_{m}'] for m in ['SUM','MEAN','mixture']}
        for f in range(3):
            vectors={};models={}
            for m in ['SUM','MEAN']:
                if seed==42:
                    path=ROOT/f'runs/g04-results-20261031/fold-{f}/probabilities.npz';mode='E01' if m=='SUM' else m;native=p04['folds'][f]['models'][mode]['classes']
                else:
                    base=ROOT/f'runs/g05-results-20261102/s{seed}-f{f}-{m.lower()}';path=base/'probabilities.npz';mode='probabilities';native=read(base/'result.json')['classes']
                with np.load(path,allow_pickle=False) as z:
                    order=z['classes'].tolist();raw=z[mode];zs=z['ids'].tolist()
                # Direct class-name decisions in the original native priority,
                # independently of the diagnosis module's integer conversion.
                col=[order.index(c) for c in native];pred=np.array(native)[raw[:,col].argmax(1)]
                models[m]={s:classes.index(str(v)) for s,v in zip(zs,pred,strict=True)}
                vectors[m]={s:raw[i,[order.index(c) for c in classes]].astype(np.float64) for i,s in enumerate(zs)}
                assert all(allp[m][lookup[s]]==models[m][s] for s in zs)
            for s in models['SUM']:
                mean=np.mean(np.array([vectors['SUM'][s],vectors['MEAN'][s]]),axis=0,dtype=np.float64)
                assert allp['mixture'][lookup[s]]==int(mean.argmax())
        for fold,mask in [(None,np.ones(len(y),dtype=bool))]+list(enumerate(foldmask)):
            section=sr if fold is None else sr['folds'][fold];ym=y[mask]
            for mode,pred in allp.items():
                pred=pred[mask];m=section['metrics'][mode];cm=confusion_matrix(ym,pred,labels=range(10));pr,re,f1,n=precision_recall_fscore_support(ym,pred,labels=range(10),zero_division=0)
                assert cm.tolist()==m['confusion_matrix']
                for key,value in [('balanced_accuracy',balanced_accuracy_score(ym,pred)),('accuracy',accuracy_score(ym,pred)),('macro_f1',f1_score(ym,pred,labels=range(10),average='macro'))]:assert abs(m[key]-value)<1e-12
                for c,row in enumerate(m['per_class']):
                    assert row['label']==classes[c] and row['support']==n[c] and row['correct']==cm[c,c] and row['predicted']==cm[:,c].sum()
                    for key,value in [('precision',pr[c]),('recall',re[c]),('f1',f1[c])]:assert abs(row[key]-value)<1e-12
                    classrows+=1
            for c,row in enumerate(section['decomposition']):
                true=ym==c;pc={m:p[mask]==c for m,p in allp.items()};lost=true&pc['SUM']&~pc['mixture'];rescued=true&~pc['SUM']&pc['mixture']
                assert row['lost_from_SUM']==int(lost.sum()) and row['rescued_from_SUM']==int(rescued.sum())
                assert row['net_correct']==int((true&pc['mixture']).sum())-int((true&pc['SUM']).sum())
                for name,condition in [('both_correct',pc['SUM']&pc['MEAN']),('SUM_only_correct',pc['SUM']&~pc['MEAN']),('MEAN_only_correct',~pc['SUM']&pc['MEAN']),('both_wrong',~pc['SUM']&~pc['MEAN'])]:
                    cohort=row['cohorts'][name];selected=true&condition
                    assert cohort['samples']==selected.sum() and cohort['mixture_correct']==(selected&pc['mixture']).sum()
                    expected=np.bincount(allp['mixture'][mask][selected],minlength=10)
                    assert [cohort['mixture_destinations'][c] for c in classes]==expected.tolist()
                assert sum(co['samples'] for co in row['cohorts'].values())==true.sum();decompositions+=1
        for mode,pred in allp.items():
            cm=np.array(sr['metrics'][mode]['confusion_matrix'])
            assert list(sr['tackle_destinations'][mode].values())==cm[t].tolist()
            assert sr['tackle_false_positive_origins'][mode]=={label:int(cm[c,t]) for c,label in enumerate(classes) if c!=t}
        for entry in sr['tackle_per_game']:
            mask=gs==entry['game_id'];is_tackle=mask&(y==t);assert entry['tackle_support']==is_tackle.sum()
            for mode,pred in allp.items():
                assert entry['tackle_correct'][mode]==(is_tackle&(pred==t)).sum()
                assert entry['tackle_false_positives'][mode]==(mask&(y!=t)&(pred==t)).sum()
            assert entry['mixture_minus_SUM_correct']==entry['tackle_correct']['mixture']-entry['tackle_correct']['SUM']
        for name,test in [('lost_from_SUM',(y==t)&(allp['SUM']==t)&(allp['mixture']!=t)),('rescued_from_SUM',(y==t)&(allp['SUM']!=t)&(allp['mixture']==t)),('both_components_wrong',(y==t)&(allp['SUM']!=t)&(allp['MEAN']!=t))]:
            assert sr['tackle_margin_diagnostics'][name]['samples']==test.sum()
    for c,row in enumerate(r['cross_seed_stability']):
        pred=np.stack([a[f's{s}_mixture'][y==c] for s in [42,43,44]]);correct=(pred==c).sum(0)
        assert row['mixture_correct_seed_count_histogram']=={str(k):int((correct==k).sum()) for k in range(4)}
        mask=(correct==0)&(pred==pred[0]).all(0)
        assert row['all_three_wrong_same_destination']=={label:int((mask&(pred[0]==i)).sum()) for i,label in enumerate(classes) if i!=c}
    proof=dict(passed=True,plan_sha256=sha(D/'plan.json'),results_sha256=sha(D/'results.json'),decisions_sha256=sha(D/'decisions.npz'),analysis_source_sha256=sha(ROOT/'scripts/diagnose_sum_mean_errors.py'),checker_sha256=sha(Path(__file__)),input_hashes_verified=len(plan['inputs']),class_metric_rows_verified=classrows,class_decompositions_verified=decompositions,games_per_seed=45,seeds=[42,43,44],unique_ids_per_seed=62159,raw_probability_decisions_recomputed=True,native_tie_priorities_preserved=True,game_counts_and_seed_persistence_verified=True,new_training=False,new_inference=False,official_validation_used=False,official_test_used=False,limits='Independent offline arithmetic/identity checks. Known development games; no fresh holdout or statistical success claim.')
    path=D/'independent-check.json';assert not path.exists();path.write_text(json.dumps(proof,indent=2),encoding='utf-8');print(json.dumps(proof,indent=2))
if __name__=='__main__':main()
