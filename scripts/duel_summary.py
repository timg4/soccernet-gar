"""G09 complete ten-class comparisons and the one preregistered fixed mixture."""
from pathlib import Path
import json
import numpy as np
from prepare_tracking_run import sha256
from analyze_tracking_run import evaluate
from summarize_grouped_validation import paired_game_bootstrap

REFERENCE=Path('/data/fs201484/tg12829/sngar-runs/g04-fixed-mixture-20261031-r1')
REFERENCE_PLAN=Path('/home/tg12829/sngar/reports/GNN/G04/plan-20261031.json')
TACKLE='PLAYER SUCCESSFUL TACKLE'

def read(path):return json.loads(Path(path).read_text())

def freeze_controls():
    files=[REFERENCE/'summary.json',REFERENCE_PLAN]+[REFERENCE/f'fold-{i}/probabilities.npz' for i in range(3)]
    assert sha256(REFERENCE_PLAN)=='47571fd86f68618b6314c816827a31be572f4b34ee05810d54b4bf3971138743'
    assert read(files[0])['complete']
    return dict(root=str(REFERENCE),hashes={str(p):sha256(p) for p in files})

def predictions(ids,values,columns,priority):
    assert len(columns)==len(set(columns))==10 and set(columns)==set(priority) and len(priority)==10
    assert values.shape==(len(ids),10) and len(ids)==len(set(ids)) and np.isfinite(values).all()
    assert ((values>=0)&(values<=1)).all() and np.allclose(values.sum(1),1,rtol=0,atol=1e-5)
    order=[columns.index(c) for c in priority]
    labels=[priority[k] for k in values[:,order].argmax(1)]
    return {'data':[dict(id=sid,labels={'action':dict(label=label,confidence=float(conf))})
                    for sid,label,conf in zip(ids,labels,values.max(1),strict=True)]}

def criterion(metrics,folds,bootstrap):
    def gain(a,b):return 100*(metrics[a]['balanced_accuracy']-metrics[b]['balanced_accuracy'])
    def foldgains(a,b):return [100*(f['metrics'][a]['balanced_accuracy']-f['metrics'][b]['balanced_accuracy']) for f in folds]
    def tackle(a):return next(r for r in metrics[a]['per_class'] if r['label']==TACKLE)
    def targeted(a,b):return tackle(a)['recall']>tackle(b)['recall'] and tackle(a)['f1']>=tackle(b)['f1']
    interval=bootstrap['gain_pp_percentile_95_interval']
    primary=bool(gain('duel','original')>0 and sum(x>0 for x in foldgains('duel','original'))>=2
                 and interval is not None and interval[0]>0 and bootstrap.get('incomplete_class_fraction',0)<=.01 and targeted('duel','original'))
    delivery=bool(gain('mixture','G04')>=.5 and sum(x>0 for x in foldgains('mixture','G04'))>=2 and targeted('mixture','G04'))
    contrasts={f'{a}-{b}':dict(gain_pp=gain(a,b),fold_gains_pp=foldgains(a,b),
                tackle_recall_delta_pp=100*(tackle(a)['recall']-tackle(b)['recall']),
                tackle_f1_delta_pp=100*(tackle(a)['f1']-tackle(b)['f1']))
                for a,b in [('duel','original'),('duel','E01'),('duel','G04'),('mixture','G04')]}
    return dict(primary_criterion_met=primary,delivery_criterion_met=delivery,criterion_met=primary and delivery,contrasts=contrasts)

def summarize(path):
    from duel_experiment import load,validate,write,REPORT
    p=load(path);root=Path(p['run_root']);assert not (root/'summary.json').exists()
    protocol=read(p['protocol_path']);source=read(protocol['source']['path'])
    classes=sorted({r['labels']['action']['label'] for r in source['data']});assert len(classes)==10
    variants=['original','duel','E01','G04','mixture'];pooled={v:{'data':[]} for v in variants}
    vectors={v:[] for v in variants};folds=[];allids=[];seen=set()
    oldplan=read(REFERENCE_PLAN)
    for fold in range(3):
        truth=read(protocol['folds'][fold]['splits']['assessment']['path']);ids=sorted(r['id'] for r in truth['data'])
        assert not seen.intersection(ids);seen.update(ids);allids.extend(ids);fp={};fv={}
        basehash=[]
        for mode in ['original','duel']:
            folder=root/'full'/f's42-f{fold}-{mode}';a,_=validate(folder);r=read(folder/'result.json')
            assert r['complete'] and not r['probe'] and r['replay']['passed'] and r['plan_sha256']==sha256(path)
            assert sha256(Path(r['checkpoint']))==r['checkpoint_sha256'] and sha256(folder/'probabilities.npz')==r['probabilities_sha256']
            basehash.append(r['base_initial_state_sha256'])
            with np.load(folder/'probabilities.npz',allow_pickle=False) as z:
                native=z['classes'].tolist();order={sid:i for i,sid in enumerate(z['ids'].tolist())}
                assert len(order)==len(z['ids']) and set(order)==set(ids)
                v=z['probabilities'][[order[s] for s in ids]]
                fp[mode]=predictions(ids,v,native,native)
                fv[mode]=v[:,[native.index(c) for c in classes]]
        assert basehash[0]==basehash[1]
        with np.load(REFERENCE/f'fold-{fold}/probabilities.npz',allow_pickle=False) as z:
            native=z['classes'].tolist();order={sid:i for i,sid in enumerate(z['ids'].tolist())}
            assert len(order)==len(z['ids']) and set(order)==set(ids)
            pick=[order[s] for s in ids];align=[native.index(c) for c in classes]
            fv['E01']=z['E01'][pick][:,align]
            mean=z['MEAN'][pick][:,align]
            priority=oldplan['folds'][fold]['models']['E01']['classes']
            fp['E01']=predictions(ids,fv['E01'],classes,priority)
            fv['G04']=(fv['E01'].astype(np.float64)+mean.astype(np.float64))/2
            fv['mixture']=(fv['duel'].astype(np.float64)+mean.astype(np.float64))/2
            for mode in ['G04','mixture']:fp[mode]=predictions(ids,fv[mode],classes,classes)
        differences=[x['id'] for x,y in zip(fp['original']['data'],fp['E01']['data'],strict=True) if x['labels']['action']['label']!=y['labels']['action']['label']]
        if differences:
            write(root/f'control-identity-error-fold-{fold}.json',dict(fold=fold,ids=differences,interpretation_stopped=True))
            raise ValueError('Fresh true Original control differs from historical E01; explain before interpretation')
        fm={v:evaluate(truth,fp[v]) for v in variants};folds.append(dict(fold=fold,metrics=fm))
        for v in variants:pooled[v]['data'].extend(fp[v]['data']);vectors[v].append(fv[v])
    assert len(seen)==len(source['data'])==62159 and len({str(r['metadata']['game_id']) for r in source['data']})==45
    metrics={v:evaluate(source,pooled[v]) for v in variants};old=read(REFERENCE/'summary.json')
    for v,key in [('E01','E01'),('G04','mixture')]:assert abs(metrics[v]['balanced_accuracy']-old['pooled_oof_metrics'][key]['balanced_accuracy'])<1e-12
    bootstrap=paired_game_bootstrap(source,pooled['original'],pooled['duel'],repeats=10000,seed=20261110)
    result=criterion(metrics,folds,bootstrap)
    values={v:np.concatenate(vectors[v]) for v in variants}
    target=root/'pooled-probabilities.npz';assert not target.exists()
    np.savez_compressed(target,ids=np.asarray(allids),classes=np.asarray(classes),**values)
    write(root/'pooled-decisions.json',pooled)
    out=dict(complete=True,plan_sha256=sha256(path),metrics=metrics,folds=folds,primary_bootstrap=bootstrap,**result,
             pooled_probabilities_sha256=sha256(target),pooled_decisions_sha256=sha256(root/'pooled-decisions.json'),
             historical_control_decisions_identical=True,automatic_adoption=False,official_validation_used=False,official_test_used=False,
             limitations='Known development games; fixed-prediction bootstrap excludes adaptive selection and retraining uncertainty. Proximity routing is not a possession/contact annotation.')
    write(root/'summary.json',out)
    write(REPORT/'ACTIVE_EXECUTION.json',dict(status='COMPLETED_PENDING_INDEPENDENT_CHECK',plan=str(path),summary=str(root/'summary.json'),run_root=str(root)))
    print(json.dumps({k:out[k] for k in ['contrasts','primary_criterion_met','delivery_criterion_met','criterion_met']},indent=2))

if __name__=='__main__':
    import sys
    summarize(Path(sys.argv[1]))
