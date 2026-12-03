"""G08 fixed contrasts, all ten classes, no ensemble/threshold search."""
from pathlib import Path
import json
import numpy as np
from prepare_tracking_run import sha256
from analyze_tracking_run import evaluate
from summarize_grouped_validation import paired_game_bootstrap

REFERENCE=Path('/data/fs201484/tg12829/sngar-runs/g04-fixed-mixture-20261031-r1')
REFERENCE_PLAN=Path('/home/tg12829/sngar/reports/GNN/G04/plan-20261031.json')
def read(p):return json.loads(Path(p).read_text())
def freeze_controls():
    files=[REFERENCE/'summary.json']+[REFERENCE/f'fold-{i}/probabilities.npz' for i in range(3)]+[REFERENCE_PLAN]
    assert sha256(REFERENCE_PLAN)=='47571fd86f68618b6314c816827a31be572f4b34ee05810d54b4bf3971138743'
    assert read(files[0])['complete']
    return dict(root=str(REFERENCE),hashes={str(p):sha256(p) for p in files})

def summarize(path):
    from readout_experiment import load,validate,write,REPORT
    approval=REPORT/'DESCRIPTIVE_APPROVAL.json'
    assert approval.exists(),'Explicit user approval required before any performance interpretation'
    consent=read(approval);assert consent['scope']=='G08 existing six runs, descriptive only, no adoption or new fits' and consent['approved'] is True
    p=load(path);root=Path(p['run_root']);assert not (root/'summary-descriptive.json').exists()
    protocol=read(p['protocol_path']);source=read(protocol['source']['path']);classes=sorted({r['labels']['action']['label'] for r in source['data']})
    pooled={v:{'data':[]} for v in ['uniform','attention','E01','G04']};folds=[];seen=set();identity_mismatches=[]
    for fold in range(3):
        truth=read(protocol['folds'][fold]['splits']['assessment']['path']);ids=sorted(r['id'] for r in truth['data'])
        assert not seen.intersection(ids);seen.update(ids);foldpred={}
        for variant in ['uniform','attention']:
            folder=root/'full'/f's42-f{fold}-{variant}';a,_=validate(folder);r=read(folder/'result.json')
            assert r['complete'] and r['replay']['passed'] and sha256(Path(r['checkpoint']))==r['checkpoint_sha256']
            assert sha256(folder/'probabilities.npz')==r['probabilities_sha256']
            with np.load(folder/'probabilities.npz',allow_pickle=False) as z:
                order={sid:i for i,sid in enumerate(z['ids'].tolist())};assert set(order)==set(ids)
                native=z['classes'].tolist();v=z['probabilities'][[order[i] for i in ids]]
                assert sorted(native)==classes and np.isfinite(v).all() and np.allclose(v.sum(1),1,atol=1e-5)
                label=[native[k] for k in v.argmax(1)];conf=v.max(1).tolist()
            foldpred[variant]={'data':[dict(id=sid,labels={'action':dict(label=l,confidence=float(c))}) for sid,l,c in zip(ids,label,conf)]}
        assert read(root/'full'/f's42-f{fold}-uniform/started.json')['initial_state_sha256']==read(root/'full'/f's42-f{fold}-attention/started.json')['initial_state_sha256']
        with np.load(REFERENCE/f'fold-{fold}/probabilities.npz',allow_pickle=False) as z:
            order={sid:i for i,sid in enumerate(z['ids'].tolist())};assert set(order)==set(ids)
            native=z['classes'].tolist();align=[native.index(c) for c in classes]
            original=z['E01'][[order[i] for i in ids]]
            for variant in ['E01','G04']:
                if variant=='E01':
                    priority=read(REFERENCE_PLAN)['folds'][fold]['models']['E01']['classes'];indices=[native.index(c) for c in priority]
                    labels=[priority[k] for k in original[:,indices].argmax(1)];conf=original.max(1)
                else:
                    v=(original[:,align].astype('float64')+z['MEAN'][[order[i] for i in ids]][:,align].astype('float64'))/2
                    labels=[classes[k] for k in v.argmax(1)];conf=v.max(1)
                foldpred[variant]={'data':[dict(id=sid,labels={'action':dict(label=l,confidence=float(c))}) for sid,l,c in zip(ids,labels,conf)]}
        control={r['id']:r['labels']['action']['label'] for r in foldpred['uniform']['data']}
        baseline={r['id']:r['labels']['action']['label'] for r in foldpred['E01']['data']}
        identity_mismatches.append(dict(fold=fold,ids=len(control),label_mismatches=sum(control[i]!=baseline[i] for i in control)))
        metrics={v:evaluate(truth,pred) for v,pred in foldpred.items()};folds.append(dict(fold=fold,metrics=metrics))
        for v in pooled:pooled[v]['data'].extend(foldpred[v]['data'])
    assert len(seen)==62159
    metrics={v:evaluate(source,pred) for v,pred in pooled.items()}
    old=read(REFERENCE/'summary.json');assert abs(metrics['E01']['balanced_accuracy']-old['pooled_oof_metrics']['E01']['balanced_accuracy'])<1e-12
    assert abs(metrics['G04']['balanced_accuracy']-old['pooled_oof_metrics']['mixture']['balanced_accuracy'])<1e-12
    contrasts={}
    for base in ['uniform','E01','G04']:
        gains=[100*(f['metrics']['attention']['balanced_accuracy']-f['metrics'][base]['balanced_accuracy']) for f in folds]
        gain=100*(metrics['attention']['balanced_accuracy']-metrics[base]['balanced_accuracy'])
        contrasts[base]=dict(gain_pp=gain,fold_gains_pp=gains)
    boot=paired_game_bootstrap(source,pooled['uniform'],pooled['attention'],repeats=10000,seed=20261103)
    ci=boot['gain_pp_percentile_95_interval'];first=contrasts['uniform'];second=contrasts['E01']
    passed=first['gain_pp']>0 and sum(v>0 for v in first['fold_gains_pp'])>=2 and ci is not None and ci[0]>0 and second['gain_pp']>=.5 and sum(v>0 for v in second['fold_gains_pp'])>=2
    out=dict(complete=True,plan_sha256=sha256(path),metrics=metrics,folds=folds,contrasts=contrasts,primary_bootstrap=boot,performance_criterion_met=bool(passed),original_control_identity_met=all(r['label_mismatches']==0 for r in identity_mismatches),identity_mismatches=identity_mismatches,criterion_met=bool(passed and all(r['label_mismatches']==0 for r in identity_mismatches)),automatic_adoption=False,exploratory_only=True,user_approval_sha256=sha256(approval),official_validation_used=False,official_test_used=False,limitations='Known development games; fixed predictions bootstrap excludes adaptive selection and retraining uncertainty.')
    write(root/'summary-descriptive.json',out);write(REPORT/'ACTIVE_EXECUTION.json',dict(status='DESCRIPTIVE_COMPLETE_PENDING_INDEPENDENT_CHECK',plan=str(path),summary=str(root/'summary-descriptive.json'),run_root=str(root)))
    print(json.dumps(dict(contrasts=contrasts,exploratory_only=True,performance_criterion_met=bool(passed),original_control_identity_met=out['original_control_identity_met'],criterion_met=out['criterion_met']),indent=2))
