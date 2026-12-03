"""Independent local G09 verifier: actual classes, full OOF counts, game CI."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'runs/graph-diagnosis-20261030/dependencies'))
import numpy as np
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def close(a,b):assert abs(float(a)-float(b))<1e-12,(a,b)

def main(back,output):
    import torch,yaml
    from diagnose_known_graph_layers import exact_classes,assemble
    from gar_models.duel_readout import DuelTracking
    torch.set_num_threads(1)
    manifest=read(back/'export-manifest.json');p=read(back/'plan.json');summary=read(back/'summary.json')
    assert sha(back/'plan.json')==manifest['plan_sha256']==summary['plan_sha256']
    assert p['experiment']=='G09' and p['reductions']==['original','duel'] and p['seeds']==[42]
    for n,spec in manifest['files'].items():assert sha(back/n)==spec['sha256'] and (back/n).stat().st_size==spec['bytes'],n
    assert sha(back/'source.zip')==p['source_archive_sha256']
    with zipfile.ZipFile(back/'source.zip') as z:
        for n,h in p['source_hashes'].items():assert sha(ROOT/n)==h==hashlib.sha256(z.read(n)).hexdigest(),n
    protocol=read(back/'protocol.json');assert sha(back/'protocol.json')==p['protocol_sha256']
    assert sha(back/'source-train.json')==protocol['source']['sha256']
    assert sha(back/'role-audit.json')==p['role_audit_sha256']
    source=read(back/'source-train.json');assert source['hf_split']=='train'
    rows={r['id']:r for r in source['data']};assert len(rows)==len(source['data'])==62159
    classes=sorted({r['labels']['action']['label'] for r in rows.values()});assert len(classes)==10
    game=lambda r:str(r['metadata']['game_id']);assert len({game(r) for r in rows.values()})==45
    splits={};covered=set()
    for fold in range(3):
        sets=[];games=[]
        for role in ['train','valid','assessment']:
            path=back/f'manifests/fold-{fold}-{role}.json';assert sha(path)==protocol['folds'][fold]['splits'][role]['sha256']
            data=read(path)['data'];ids={r['id'] for r in data};assert len(ids)==len(data) and all(r==rows[r['id']] for r in data)
            assert {r['labels']['action']['label'] for r in data}==set(classes)
            sets.append(ids);games.append({game(r) for r in data});splits[fold,role]=data
        assert list(map(len,games))==[24,6,15] and set.union(*sets)==set(rows)
        for i,j in [(0,1),(0,2),(1,2)]:assert not sets[i]&sets[j] and not games[i]&games[j]
        assert not covered&sets[2];covered|=sets[2]
    assert covered==set(rows)
    for original,h in p['controls']['hashes'].items():
        path=Path(original);target='controls/'+(path.parent.name+'.npz' if path.name=='probabilities.npz' else 'plan.json' if path.name.startswith('plan-') else path.name)
        assert sha(back/target)==h
    oldplan=read(back/'controls/plan.json');scope,_,_=exact_classes();models=[];allids=[];allpred={v:[] for v in ['original','duel','E01','G04','mixture']};allvectors={v:[] for v in allpred};foldmetrics=[]
    def stats(ids,pred):
        y=np.asarray([classes.index(rows[s]['labels']['action']['label']) for s in ids]);cm=confusion_matrix(y,pred,labels=range(10))
        precision,recall,f1,support=precision_recall_fscore_support(y,pred,labels=range(10),zero_division=0)
        return dict(balanced_accuracy=float(recall.mean()),macro_f1=float(f1.mean()),accuracy=float(np.trace(cm)/cm.sum()),confusion_matrix=cm.tolist(),
                    per_class=[dict(label=c,support=int(support[i]),correct=int(cm[i,i]),predicted=int(cm[:,i].sum()),recall=float(recall[i]),precision=float(precision[i]),f1=float(f1[i])) for i,c in enumerate(classes)])
    def check_metric(actual,expected):
        for key in ['balanced_accuracy','macro_f1','accuracy']:close(actual[key],expected[key])
        assert actual['confusion_matrix']==expected['confusion_matrix']
        for a,b in zip(actual['per_class'],expected['per_class'],strict=True):
            assert a['label']==b['label'] and [a[k] for k in ['support','correct','predicted']]==[b[k] for k in ['support','correct','predicted']]
            for key in ['recall','precision','f1']:close(a[key],b[key])
    for fold in range(3):
        ids=sorted(r['id'] for r in splits[fold,'assessment']);allids+=ids;vectors={};pred={}
        for mode in ['original','duel']:
            folder=back/'full'/f's42-f{fold}-{mode}';r=read(folder/'result.json');a=read(folder/'manifest-audit.json')
            assert r['complete'] and not r['probe'] and r['seed']==42 and r['fold']==fold and r['duel_mode']==mode
            assert r['factory']=='gar_models.duel_readout.build_model' and r['variant']=='original' and r['neighbour_aggregation']=='sum'
            assert r['plan_sha256']==a['plan_sha256']==sha(back/'plan.json') and not r['official_validation_used'] and not r['official_test_used']
            for name,key in [('checkpoint.pt','checkpoint_sha256'),('native-checkpoint.pt','native_checkpoint_sha256'),('inner-history.json','historical_sha256'),('probabilities.npz','probabilities_sha256')]:assert sha(folder/name)==r[key]
            config=yaml.safe_load((folder/'config.yaml').read_text());assert sha(folder/'config.yaml')==a['config_sha256'] and config['TRAIN']==p['training_recipe']
            assert config['DATA']['common']['splits']['test']==config['DATA']['common']['splits']['valid']
            state=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True);raw=torch.load(folder/'native-checkpoint.pt',map_location='cpu',weights_only=True)
            assert state['gar_model']['duel_mode']==mode and state['gar_model']['classes']==r['classes']
            assert state['epoch']==raw['epoch'] and state['monitor']==raw['monitor']=='balanced_accuracy' and state['mode']==raw['mode']=='max'
            base_state=state['state_dict'] if mode=='original' else {k[5:]:v for k,v in state['state_dict'].items() if k.startswith('base.')}
            base=assemble(scope,dict(state_dict=base_state));model=base if mode=='original' else DuelTracking(base)
            model.load_state_dict(state['state_dict'],strict=True);assert sum(x.numel() for x in model.parameters())==(180510 if mode=='original' else 182782)
            inner={r['id']:r for r in splits[fold,'valid']};truth_inner={s:r['labels']['action']['label'] for s,r in inner.items()}
            def inner_ba(document):
                indexed={r['id']:r['labels']['action'] for r in document['data']};assert len(indexed)==len(document['data']) and set(indexed)==set(inner)
                return np.mean([sum(indexed[s]['label']==c for s in inner if truth_inner[s]==c)/sum(truth_inner[s]==c for s in inner) for c in classes])
            close(inner_ba(read(folder/'inner-history.json')),state['best_metric']);close(raw['best_metric'],state['best_metric'])
            first={r['id']:r['labels']['action'] for r in read(folder/'inner-history.json')['data']};second={r['id']:r['labels']['action'] for r in read(folder/'inner-replay.json')['data']}
            assert len(first)==len(read(folder/'inner-history.json')['data']) and len(second)==len(read(folder/'inner-replay.json')['data'])
            assert first.keys()==second.keys() and all(first[s]['label']==second[s]['label'] for s in first)
            delta=max(abs(first[s]['confidence']-second[s]['confidence']) for s in first);assert delta<=1e-6
            close(delta,r['replay']['max_confidence_difference']);assert r['replay']['label_mismatches']==0 and r['replay']['passed']
            history=read(folder/'training-history-index.json');assert set(map(int,history))==set(range(1,max(map(int,history))+1))
            for epoch,record in history.items():close(inner_ba(read(folder/f'inner-histories/predictions_valid_epoch_{epoch}.json')),record['metric'])
            task=2*fold+(mode=='duel');logs=list((back/'logs').glob(f'full-*_{task}.out'));assert len(logs)==1
            early=re.findall(r'Early stopping at epoch (\d+):',logs[0].read_text(errors='replace'))
            last=max(map(int,history));assert not early or early==[str(last)]
            eligible=[i for i in sorted(map(int,history)) if not early or i<last]
            best=max(eligible,key=lambda i:history[str(i)]['metric']);assert state['epoch']==best
            with np.load(folder/'probabilities.npz',allow_pickle=False) as z:
                native=z['classes'].tolist();order={s:i for i,s in enumerate(z['ids'].tolist())};assert len(order)==len(ids)==len(z['ids']) and set(order)==set(ids)
                assert native==r['classes'] and sorted(native)==classes
                v=z['probabilities'][[order[s] for s in ids]];assert v.shape==(len(ids),10) and np.isfinite(v).all() and ((v>=0)&(v<=1)).all() and np.allclose(v.sum(1),1,rtol=0,atol=1e-5)
                pred[mode]=np.asarray([classes.index(native[k]) for k in v.argmax(1)]);vectors[mode]=v[:,[native.index(c) for c in classes]]
            models.append(dict(fold=fold,mode=mode,epoch=best,replay_max_confidence_delta=delta,strict_load=True))
        with np.load(back/f'controls/fold-{fold}.npz',allow_pickle=False) as z:
            native=z['classes'].tolist();order={s:i for i,s in enumerate(z['ids'].tolist())};pick=[order[s] for s in ids];align=[native.index(c) for c in classes]
            e01=z['E01'][pick][:,align];mean=z['MEAN'][pick][:,align];priority=oldplan['folds'][fold]['models']['E01']['classes']
            vectors['E01']=e01
            pred['E01']=np.asarray([classes.index(priority[k]) for k in e01[:,[classes.index(c) for c in priority]].argmax(1)])
            for mode,v in [('G04',(e01.astype('float64')+mean.astype('float64'))/2),('mixture',(vectors['duel'].astype('float64')+mean.astype('float64'))/2)]:pred[mode]=v.argmax(1);vectors[mode]=v
        assert np.array_equal(pred['original'],pred['E01'])
        fm={v:stats(ids,pred[v]) for v in allpred};foldmetrics.append(fm)
        for v in allpred:check_metric(fm[v],summary['folds'][fold]['metrics'][v]);allpred[v].extend(pred[v].tolist());allvectors[v].append(vectors[v])
    assert sha(back/'pooled-probabilities.npz')==summary['pooled_probabilities_sha256'] and sha(back/'pooled-decisions.json')==summary['pooled_decisions_sha256']
    with np.load(back/'pooled-probabilities.npz',allow_pickle=False) as z:
        assert z['ids'].tolist()==allids and z['classes'].tolist()==classes
        for v in allvectors:assert np.array_equal(z[v],np.concatenate(allvectors[v]))
    documents=read(back/'pooled-decisions.json')
    for v in allpred:
        assert [r['id'] for r in documents[v]['data']]==allids
        assert [classes.index(r['labels']['action']['label']) for r in documents[v]['data']]==allpred[v]
    metrics={v:stats(allids,np.asarray(allpred[v])) for v in allpred}
    for v in allpred:check_metric(metrics[v],summary['metrics'][v])
    y=np.asarray([classes.index(rows[s]['labels']['action']['label']) for s in allids]);games=sorted({game(r) for r in rows.values()});ng=len(games)
    support=np.zeros((ng,10),dtype='int64');correct=np.zeros((2,ng,10),dtype='int64')
    for j,s in enumerate(allids):
        g=games.index(game(rows[s]));support[g,y[j]]+=1
        for k,v in enumerate(['original','duel']):correct[k,g,y[j]]+=int(allpred[v][j]==y[j])
    rng=np.random.default_rng(20261110);gains=[];invalid=0
    for _ in range(10000):
        sampled=rng.integers(ng,size=ng);den=support[sampled].sum(0)
        if (den==0).any():invalid+=1;continue
        counts=correct[:,sampled,:].sum(1);gains.append(100*np.mean((counts[1]-counts[0])/den))
    ci=np.quantile(gains,[.025,.975]).tolist() if gains and invalid<=100 else None
    boot=summary['primary_bootstrap'];assert invalid==boot['incomplete_class_repeats']
    assert ci==boot['gain_pp_percentile_95_interval']
    tackle=classes.index('PLAYER SUCCESSFUL TACKLE')
    targeted=lambda a,b:metrics[a]['per_class'][tackle]['recall']>metrics[b]['per_class'][tackle]['recall'] and metrics[a]['per_class'][tackle]['f1']>=metrics[b]['per_class'][tackle]['f1']
    primary=metrics['duel']['balanced_accuracy']>metrics['original']['balanced_accuracy'] and sum(f['duel']['balanced_accuracy']>f['original']['balanced_accuracy'] for f in foldmetrics)>=2 and ci is not None and ci[0]>0 and targeted('duel','original')
    delivery=100*(metrics['mixture']['balanced_accuracy']-metrics['G04']['balanced_accuracy'])>=.5 and sum(f['mixture']['balanced_accuracy']>f['G04']['balanced_accuracy'] for f in foldmetrics)>=2 and targeted('mixture','G04')
    assert bool(primary)==summary['primary_criterion_met'] and bool(delivery)==summary['delivery_criterion_met'] and bool(primary and delivery)==summary['criterion_met']
    proof=dict(passed=True,files_verified=len(manifest['files']),frozen_sources=len(p['source_hashes']),ids=62159,games=45,classes=classes,models=models,metrics=metrics,bootstrap_ci=ci,missing_class_resamples=invalid,primary_criterion_met=bool(primary),delivery_criterion_met=bool(delivery),criterion_met=bool(primary and delivery),official_validation_used=False,official_test_used=False,limits='Known adaptive development evidence, no new holdout or competition result.')
    assert not output.exists();output.write_text(json.dumps(proof,indent=2),encoding='utf-8');print(json.dumps({k:proof[k] for k in ['passed','ids','games','primary_criterion_met','delivery_criterion_met','criterion_met']},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--evidence',type=Path,default=ROOT/'runs/g09-results-20261110');parser.add_argument('--output',type=Path,default=ROOT/'reports/GNN/G09/independent-results-20261110.json');args=parser.parse_args();main(args.evidence,args.output)
