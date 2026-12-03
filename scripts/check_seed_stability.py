"""Independent local G05 verifier; no fitting, no official valid/test reads."""
from pathlib import Path
from collections import Counter
import json,hashlib,sys,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import yaml
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,balanced_accuracy_score

BACK=ROOT/'runs/g05-results-20261102'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b):assert abs(float(a)-float(b))<1e-12,(a,b)
def main():
    import torch
    from diagnose_known_graph_layers import exact_classes,assemble
    from gar_models.aggregation import configure_aggregation
    torch.set_num_threads(1)
    manifest=read(BACK/'export-manifest.json');p=read(BACK/'plan.json');summary=read(BACK/'summary.json')
    assert sha(BACK/'plan.json')==manifest['plan_sha256']=='a61929713b8e8471eb589e5de672a08a7acf035cebc0d9e8ccf946646a50b7e5'
    assert sha(BACK/'source.zip')==p['source_archive_sha256']=='c664c112522b589696b3290db510cab39bd28d20aa7d21e81b96c3030aa8f935'
    for n,spec in manifest['files'].items():assert sha(BACK/n)==spec['sha256'] and (BACK/n).stat().st_size==spec['bytes'],n
    with zipfile.ZipFile(BACK/'source.zip') as z:
        for n,h in p['source_hashes'].items():assert sha(ROOT/n)==h==hashlib.sha256(z.read(n)).hexdigest(),n
    protocol=read(BACK/'protocol.json');assert sha(BACK/'protocol.json')==p['protocol_sha256']
    assert sha(BACK/'source-train.json')==protocol['source']['sha256']
    assert sha(BACK/'role-audit.json')==p['role_audit_sha256']
    source=read(BACK/'source-train.json');assert source['hf_split']=='train'
    index={r['id']:r for r in source['data']};assert len(index)==len(source['data'])==62159
    classes=sorted({r['labels']['action']['label'] for r in index.values()});assert len(classes)==10
    def game(r):return str(r['metadata']['game_id'])
    assert len({game(r) for r in index.values()})==45
    splits={};all_assess=set()
    for fold in range(3):
        sets=[];games=[]
        for role in ('train','valid','assessment'):
            file=BACK/f'manifests/fold-{fold}-{role}.json';expected=protocol['folds'][fold]['splits'][role]
            assert sha(file)==expected['sha256']
            rows=read(file)['data'];ids={r['id'] for r in rows};gs={game(r) for r in rows}
            assert len(ids)==len(rows) and all(r==index[r['id']] for r in rows)
            assert {r['labels']['action']['label'] for r in rows}==set(classes)
            sets.append(ids);games.append(gs);splits[fold,role]=rows
        assert list(map(len,games))==[24,6,15]
        assert set.union(*sets)==set(index)
        for i,j in [(0,1),(0,2),(1,2)]:assert not sets[i]&sets[j] and not games[i]&games[j]
        assert not all_assess&sets[2];all_assess|=sets[2]
    assert all_assess==set(index)
    scope,_,_=exact_classes();initials={};checked_models=[];outputs={};criterion=[]
    for seed in (43,44):
        allids=[];alltruth=[];allpred={k:[] for k in ('sum','mean','mixture')};foldgains=[]
        for fold in range(3):
            truth={r['id']:r for r in splits[fold,'assessment']};ids=sorted(truth);vectors={};predictions={}
            y=np.array([classes.index(truth[i]['labels']['action']['label']) for i in ids])
            for reduction in ('sum','mean'):
                folder=BACK/f's{seed}-f{fold}-{reduction}';r=read(folder/'result.json');a=read(folder/'manifest-audit.json')
                assert r['complete'] and not r['probe'] and r['aggregation']==reduction and r['seed']==seed and r['fold']==fold
                assert not r['official_validation_used'] and not r['official_test_used']
                assert r['plan_sha256']==sha(BACK/'plan.json')==a['plan_sha256']
                assert sha(folder/'checkpoint.pt')==r['checkpoint_sha256']
                assert sha(folder/'native-checkpoint.pt')==r['native_checkpoint_sha256']
                assert sha(folder/'inner-history.json')==r['historical_sha256']
                assert sha(folder/'probabilities.npz')==r['probabilities_sha256']
                assert sha(folder/'config.yaml')==a['config_sha256']
                config=yaml.safe_load((folder/'config.yaml').read_text());assert config['TRAIN']==p['training_recipe']
                assert config['SYSTEM']['reproducibility']['seed']==seed
                for role in ('train','valid','assessment'):assert a[role]==protocol['folds'][fold]['splits'][role]
                ref=yaml.safe_load((ROOT/'configs/upstream_tracking.yaml').read_text());assert config['MODEL']==ref['MODEL'] and config['DATA']['inputs']==ref['DATA']['inputs']
                assert config['DATA']['common']['splits']['test']==config['DATA']['common']['splits']['valid']
                replay=read(folder/'replay-check.json');assert replay==r['replay'] and replay['passed'] and replay['label_mismatches']==0 and replay['max_confidence_difference']<=1e-6
                state=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True)
                assert state['epoch']==replay['epoch'] and state['gar_model']['aggregation']==reduction
                assert state['gar_model']['classes']==r['classes'] and state['gar_model']['initial_state_sha256']==r['initial_state_sha256']
                model=configure_aggregation(assemble(scope,state),reduction)
                assert all(l.conv.aggr==('mean' if reduction=='mean' else 'add') for l in model.backbone.gcn_layers)
                assert sum(v.numel() for v in model.parameters())==180510
                history=read(folder/'inner-history.json')['data'];hi={v['id']:v for v in history}
                valid={v['id']:v for v in splits[fold,'valid']};assert len(hi)==len(history)==len(valid) and set(hi)==set(valid)
                iy=[classes.index(valid[i]['labels']['action']['label']) for i in sorted(valid)]
                ip=[classes.index(hi[i]['labels']['action']['label']) for i in sorted(valid)]
                close(state['best_metric'],balanced_accuracy_score(iy,ip))
                assert all(0<=v['labels']['action']['confidence']<=1 for v in history)
                initials.setdefault(seed,set()).add(r['initial_state_sha256'])
                with np.load(folder/'probabilities.npz',allow_pickle=False) as z:
                    native=z['classes'].tolist();assert sorted(native)==classes
                    idlist=z['ids'].tolist();order={v:j for j,v in enumerate(idlist)};assert len(order)==len(idlist) and set(order)==set(ids)
                    v=z['probabilities'][[order[i] for i in ids]]
                    assert v.shape==(len(ids),10) and v.dtype==np.float32 and np.isfinite(v).all() and v.min()>=0 and v.max()<=1
                    assert np.allclose(v.sum(1),1,atol=1e-5)
                    predictions[reduction]=np.array([classes.index(native[k]) for k in np.argmax(v,axis=1)])
                    vectors[reduction]=v[:,[native.index(c) for c in classes]].astype(np.float64)
                checked_models.append(dict(seed=seed,fold=fold,reduction=reduction,epoch=state['epoch'],checkpoint_sha256=r['checkpoint_sha256'],strict_loaded=True))
            predictions['mixture']=np.stack([vectors['sum'],vectors['mean']],axis=0).mean(axis=0).argmax(axis=1)
            byvariant={}
            for variant,pred in predictions.items():
                ba=balanced_accuracy_score(y,pred);byvariant[variant]=ba
                native_metrics=summary['seeds'][str(seed)]['folds'][fold]['metrics'][variant]
                close(ba,native_metrics['balanced_accuracy'])
                assert confusion_matrix(y,pred,labels=range(10)).tolist()==native_metrics['confusion_matrix']
                allpred[variant].extend(pred)
            foldgains.append(100*(byvariant['mixture']-byvariant['sum']))
            allids.extend(ids);alltruth.extend(y)
        y=np.array(alltruth);gs=np.array([game(index[i]) for i in allids]);assert len(allids)==len(set(allids))==62159
        metrics={}
        for variant,predlist in allpred.items():
            pred=np.array(predlist);ba=balanced_accuracy_score(y,pred);pr,re,f1,support=precision_recall_fscore_support(y,pred,labels=range(10),zero_division=0)
            expected=summary['seeds'][str(seed)]['metrics'][variant];close(ba,expected['balanced_accuracy'])
            assert confusion_matrix(y,pred,labels=range(10)).tolist()==expected['confusion_matrix']
            for c,item in enumerate(expected['per_class']):
                assert item['label']==classes[c] and item['support']==support[c] and item['correct']==int(((y==c)&(pred==c)).sum())
                for key,value in [('recall',re[c]),('precision',pr[c]),('f1',f1[c])]:close(item[key],value)
            metrics[variant]=expected
        # Different resampling implementation: bincount weights over per-game class totals.
        unique=sorted(set(gs));support=np.array([[((gs==g)&(y==c)).sum() for c in range(10)] for g in unique])
        correct={v:np.array([[((gs==g)&(y==c)&(np.array(allpred[v])==c)).sum() for c in range(10)] for g in unique]) for v in ('sum','mixture')}
        rng=np.random.default_rng(20261101);boot=[];missing=0
        for _ in range(10000):
            weights=np.bincount(rng.choice(45,size=45,replace=True),minlength=45);den=weights@support
            if (den==0).any():missing+=1;continue
            boot.append(100*(((weights@correct['mixture'])/den).mean()-((weights@correct['sum'])/den).mean()))
        ci=np.quantile(boot,[.025,.975]);reported=summary['seeds'][str(seed)]
        assert np.allclose(ci,reported['paired_game_bootstrap_95_interval_pp'],atol=1e-12,rtol=0) and missing==reported['incomplete_draws']
        gain=100*(metrics['mixture']['balanced_accuracy']-metrics['sum']['balanced_accuracy']);close(gain,reported['gain_pp'])
        passed=bool(gain>0 and sum(g>0 for g in foldgains)>=2);assert passed==reported['criterion_met'];criterion.append(passed)
        outputs[str(seed)]=dict(metrics=metrics,gain_pp=gain,fold_gains_pp=foldgains,bootstrap_ci_pp=ci.tolist(),criterion_met=passed)
    assert all(len(v)==1 for v in initials.values()) and initials[43]!=initials[44]
    assert all(criterion)==summary['criterion_met']
    report=dict(passed=True,plan_sha256=sha(BACK/'plan.json'),export_files_verified=len(manifest['files']),frozen_sources_verified=len(p['source_hashes']),
        ids_per_seed=62159,games=45,classes=classes,checked_models=checked_models,seeds=outputs,criterion_met=all(criterion),
        limits='Strict local loading and recorded native inner replays checked; no fresh complete inference. Known development games, not independent holdout.',official_validation_used=False,official_test_used=False)
    out=ROOT/'reports/GNN/G05/independent-check-20261102.json';out.write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(passed=True,criterion_met=all(criterion),seeds={k:{n:v[n] for n in ['gain_pp','fold_gains_pp','bootstrap_ci_pp','criterion_met']} for k,v in outputs.items()}),indent=2))
if __name__=='__main__':main()
