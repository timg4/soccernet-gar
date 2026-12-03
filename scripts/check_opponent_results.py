"""Independent local G07 verifier; no fitting, no official valid/test reads."""
from pathlib import Path
from collections import Counter
import json,hashlib,sys,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import yaml
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,balanced_accuracy_score

BACK=ROOT/'runs/g07-results-20261102'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b):assert abs(float(a)-float(b))<1e-12,(a,b)
def main():
    import torch
    from diagnose_known_graph_layers import exact_classes,assemble
    torch.set_num_threads(1)
    manifest=read(BACK/'export-manifest.json');p=read(BACK/'plan.json');summary=read(BACK/'summary.json')
    assert sha(BACK/'plan.json')==manifest['plan_sha256']=='c1620783c1f980a988fab1d8ec16ab882aa098638c11069e2c9a262adce814cb'
    assert sha(BACK/'source.zip')==p['source_archive_sha256']=='8963d388968a6e383cf0cc580b335bc32e916755e79c4658d29942a50f301ca2'
    for n,spec in manifest['files'].items():assert sha(BACK/n)==spec['sha256'] and (BACK/n).stat().st_size==spec['bytes'],n
    with zipfile.ZipFile(BACK/'source.zip') as z:
        for n,h in p['source_hashes'].items():assert sha(ROOT/n)==h==hashlib.sha256(z.read(n)).hexdigest(),n
    rp=read(BACK/'recovery-plan.json')
    assert sha(BACK/'recovery-plan.json')==manifest['recovery_plan_sha256']==summary['plan_sha256']=='6f52a9512ed6ef804b739a6077e225a285f5cbbb5ae98f2d6ce5466b1a14a994'
    assert rp['original_plan_sha256']==sha(BACK/'plan.json')==summary['original_plan_sha256'] and rp['training'] is False
    assert sha(BACK/'recovery-source.zip')==rp['source_archive_sha256']
    with zipfile.ZipFile(BACK/'recovery-source.zip') as z:
        for n,h in rp['sources'].items():assert sha(ROOT/n)==h==hashlib.sha256(z.read(n)).hexdigest(),n
    bound=read(BACK/'bound-artifact-map.json');assert bound.keys()==rp['artifacts'].keys()
    for n,h in rp['artifacts'].items():assert sha(BACK/bound[n])==h,n
    start=read(ROOT/'reports/GNN/G07/independent-start-check-20261102.json')
    for n,h in start['scheduler_repair'].items():assert sha(ROOT/n)==sha(BACK/'technical-start'/n)==h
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
    from pathlib import PurePosixPath
    for name,h in p['controls']['hashes'].items():
        path=PurePosixPath(name)
        target='controls/'+path.parent.name+'.npz' if path.name=='probabilities.npz' else ('controls/plan.json' if path.name.startswith('plan-') else 'controls/'+path.name)
        assert sha(BACK/target)==h
    integration=read(BACK/'integration.json')
    assert sha(BACK/'integration.json')==p['integration_sha256'] and integration['passed']
    assert len(integration['selected_ids'])==15 and set(integration['selected_ids'])<=index.keys()
    assert {index[i]['labels']['action']['label'] for i in integration['selected_ids']}==set(classes)
    for c in integration['checks']:
        assert c['brute_force_topology_exact'] and c['features_exact'] and c['control_logits_exact_train_eval']
    reference=read(BACK/'controls/plan.json');scope,_,_=exact_classes()
    pooled={v:[] for v in ['control','opponents','E01','G04']};allids=[];ally=[];initial=set();models=[];folds=[]
    def check_metrics(y,pred,m):
        cm=confusion_matrix(y,pred,labels=range(10));pr,re,f1,support=precision_recall_fscore_support(y,pred,labels=range(10),zero_division=0)
        close(m['balanced_accuracy'],re.mean());close(m['accuracy'],np.mean(y==pred));close(m['macro_f1'],f1.mean())
        assert cm.tolist()==m['confusion_matrix'] and m['classes']==classes and m['samples']==len(y)
        for i,entry in enumerate(m['per_class']):
            assert entry['label']==classes[i] and entry['support']==support[i] and entry['correct']==cm[i,i]
            assert entry['predicted']==cm[:,i].sum()
            for key,value in [('recall',re[i]),('precision',pr[i]),('f1',f1[i])]:close(entry[key],value)
    for fold in range(3):
        truth={r['id']:r for r in splits[fold,'assessment']};ids=sorted(truth);predictions={}
        y=np.array([classes.index(truth[i]['labels']['action']['label']) for i in ids])
        for mode in ['control','opponents']:
            folder=BACK/f's42-f{fold}-{mode}';r=read(folder/'result.json');a=read(folder/'manifest-audit.json');state=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True)
            assert r['complete'] and not r['probe'] and r['seed']==42 and r['fold']==fold and r['aggregation']=='sum' and r['graph_mode']==mode
            assert r['factory']==state['gar_model']['factory']=='opensportslib.models.base.tracking.TrackingModel'
            assert state['gar_model']['aggregation']=='sum' and state['gar_model']['graph_mode']==mode and state['gar_model']['classes']==r['classes']
            assert r['plan_sha256']==a['plan_sha256']==sha(BACK/'plan.json')
            assert not r['official_validation_used'] and not r['official_test_used']
            for name,key in [('checkpoint.pt','checkpoint_sha256'),('native-checkpoint.pt','native_checkpoint_sha256'),('inner-history.json','historical_sha256'),('probabilities.npz','probabilities_sha256')]:assert sha(folder/name)==r[key]
            assert sha(folder/'config.yaml')==a['config_sha256']
            cfg=yaml.safe_load((folder/'config.yaml').read_text());ref=yaml.safe_load((ROOT/'configs/upstream_tracking.yaml').read_text())
            assert cfg['TRAIN']==p['training_recipe'] and cfg['MODEL']==ref['MODEL'] and cfg['DATA']['inputs']==ref['DATA']['inputs']
            assert cfg['SYSTEM']['reproducibility']['seed']==42
            assert cfg['DATA']['common']['splits']['test']==cfg['DATA']['common']['splits']['valid']
            for role in ['train','valid','assessment']:assert a[role]==protocol['folds'][fold]['splits'][role]
            replay=read(folder/'replay-check.json');assert replay==r['replay'] and replay['passed'] and replay['label_mismatches']==0 and replay['max_confidence_difference']<=1e-6
            assert replay['epoch']==state['epoch'] and replay['checkpoint_sha256']==r['checkpoint_sha256']
            frozen=read(folder/'assessment-frozen.json');assert frozen['checkpoint_sha256']==r['checkpoint_sha256'] and frozen['inner_replay_passed']
            assert frozen['assessment_manifest_sha256' if r.get('recovery') else 'manifest_sha256']==a['assessment']['sha256']
            assert state['monitor']=='balanced_accuracy' and state['mode']=='max' and all(torch.isfinite(v).all() for v in state['state_dict'].values())
            model=assemble(scope,state);assert sum(v.numel() for v in model.parameters())==180510
            assert r['data_factory']=='gar_models.opponent_dataset.OpponentDataset' and state['gar_model']==read(folder/'started.json')
            assert a['reduction']==mode and r['variant']=='original'
            hist=read(folder/'inner-history.json')['data'];hi={v['id']:v for v in hist};valid={v['id']:v for v in splits[fold,'valid']}
            assert len(hi)==len(hist)==len(valid) and hi.keys()==valid.keys()
            iy=[classes.index(valid[i]['labels']['action']['label']) for i in sorted(valid)];ip=[classes.index(hi[i]['labels']['action']['label']) for i in sorted(valid)]
            close(state['best_metric'],balanced_accuracy_score(iy,ip));initial.add(r['initial_state_sha256'])
            if r.get('recovery'):
                case=next(c for c in rp['cases'] if c['fold']==fold and c['mode']==mode)
                assert r['training_performed'] is False and r['training_seconds'] is None
                assert r['recovery_plan_sha256']==a['recovery_plan_sha256']==frozen['recovery_plan_sha256']==sha(BACK/'recovery-plan.json')
                assert state['epoch']==case['epoch'] and sha(folder/'native-checkpoint.pt')==case['checkpoint_sha256'] and sha(folder/'inner-history.json')==case['historical_sha256']
                native_state=torch.load(folder/'native-checkpoint.pt',map_location='cpu',weights_only=True)
                assert native_state['state_dict'].keys()==state['state_dict'].keys()
                assert all(torch.equal(v,native_state['state_dict'][k]) for k,v in state['state_dict'].items())
                oldcfgpath=case['source_run']+'/config.yaml';oldcfg=yaml.safe_load((BACK/bound[oldcfgpath]).read_text())
                assert a['original_config_sha256']==sha(BACK/bound[oldcfgpath])
                paths=cfg['SYSTEM']['paths'];oldpaths=oldcfg['SYSTEM']['paths'];assert paths.keys()==oldpaths.keys()
                cfg['SYSTEM']['paths']=oldpaths;assert cfg==oldcfg
                audit=read(BACK/'diagnosis'/('inner-history-audit.json' if fold==1 else 'inner-history-audit-control.json'))
                assert len(audit['histories'])==case['terminal_epoch'] and [h['epoch'] for h in audit['histories']]==list(range(1,case['terminal_epoch']+1))
                eligible=[h for h in audit['histories'] if h['epoch']<case['terminal_epoch']]
                assert max(eligible,key=lambda h:h['balanced_accuracy'])['epoch']==case['epoch']==audit['native_epoch']
                selected=next(h for h in audit['histories'] if h['epoch']==case['epoch']);assert selected['sha256']==case['historical_sha256'];close(selected['balanced_accuracy'],state['best_metric'])
                replayrows=read(folder/'inner-replay.json')['data'];ri={v['id']:v['labels']['action'] for v in replayrows}
                assert len(ri)==len(replayrows)==len(hi) and ri.keys()==hi.keys()
                assert all(ri[i]['label']==hi[i]['labels']['action']['label'] for i in hi)
                maximum=max(abs(ri[i]['confidence']-hi[i]['labels']['action']['confidence']) for i in hi)
                close(maximum,replay['max_confidence_difference']);assert maximum<=1e-6
                diagnostic=next(v for v in read(BACK/'diagnosis/gpu-replays.json') if v['fold']==fold and v['graph_mode']==mode)
                assert diagnostic['checkpoint_sha256']==case['checkpoint_sha256'] and diagnostic['snapshot_vs_own_history']['passed']
            with np.load(folder/'probabilities.npz',allow_pickle=False) as z:
                native=z['classes'].tolist();order={v:j for j,v in enumerate(z['ids'].tolist())}
                assert sorted(native)==classes and len(order)==len(z['ids']) and set(order)==set(ids)
                v=z['probabilities'][[order[i] for i in ids]]
                assert v.shape==(len(ids),10) and v.dtype==np.float32 and np.isfinite(v).all() and v.min()>=0 and v.max()<=1 and np.allclose(v.sum(1),1,atol=1e-5)
                predictions[mode]=np.array([classes.index(native[k]) for k in v.argmax(1)])
            models.append(dict(fold=fold,mode=mode,epoch=state['epoch'],strict_loaded=True,checkpoint_sha256=r['checkpoint_sha256']))
        with np.load(BACK/f'controls/fold-{fold}.npz',allow_pickle=False) as z:
            order={sid:j for j,sid in enumerate(z['ids'].tolist())};assert len(order)==len(z['ids']) and set(order)==set(ids)
            native=z['classes'].tolist();priority=reference['folds'][fold]['models']['E01']['classes']
            v=z['E01'][[order[i] for i in ids]];labels=[priority[k] for k in v[:,[native.index(c) for c in priority]].argmax(1)]
            predictions['E01']=np.array([classes.index(c) for c in labels])
            components=np.stack([z[key][[order[i] for i in ids]][:,[native.index(c) for c in classes]].astype('float64') for key in ['E01','MEAN']])
            predictions['G04']=components.mean(0).argmax(1)
        assert np.array_equal(predictions['control'],predictions['E01'])
        for mode,pred in predictions.items():check_metrics(y,pred,summary['folds'][fold]['metrics'][mode]);pooled[mode].extend(pred)
        allids.extend(ids);ally.extend(y)
        folds.append({base:100*(balanced_accuracy_score(y,predictions['opponents'])-balanced_accuracy_score(y,predictions[base])) for base in ['control','E01','G04']})
    assert len(initial)==1 and len(allids)==len(set(allids))==62159
    assert initial=={'9a795b8b16525e8b73862e1161f6204ca7fd66d130e99b00ac690e2d81d96d00'} and summary['historical_control_label_mismatches']==0
    y=np.array(ally);games=np.array([game(index[i]) for i in allids]);metrics={}
    for mode,values in pooled.items():
        pred=np.array(values);check_metrics(y,pred,summary['metrics'][mode]);metrics[mode]=summary['metrics'][mode]
    old=read(BACK/'controls/summary.json')
    for mode,key in [('E01','E01'),('G04','mixture')]:close(metrics[mode]['balanced_accuracy'],old['pooled_oof_metrics'][key]['balanced_accuracy'])
    contrasts={}
    for base in ['control','E01','G04']:
        gain=100*(metrics['opponents']['balanced_accuracy']-metrics[base]['balanced_accuracy']);close(gain,summary['contrasts'][base]['gain_pp'])
        assert np.allclose([f[base] for f in folds],summary['contrasts'][base]['fold_gains_pp'],rtol=0,atol=1e-12)
        contrasts[base]=dict(gain_pp=gain,fold_gains_pp=[f[base] for f in folds])
    unique=sorted(set(games));support=np.array([[((games==g)&(y==c)).sum() for c in range(10)] for g in unique])
    counts={m:np.array([[((games==g)&(y==c)&(np.array(pooled[m])==c)).sum() for c in range(10)] for g in unique]) for m in ['control','opponents']}
    rng=np.random.default_rng(20261102);draws=[];missing=0
    for _ in range(10000):
        w=np.bincount(rng.choice(45,45,replace=True),minlength=45);den=w@support
        if (den==0).any():missing+=1;continue
        draws.append(100*np.mean((w@(counts['opponents']-counts['control']))/den))
    boot=summary['primary_bootstrap'];assert boot['incomplete_class_repeats']==missing
    ci=np.quantile(draws,[.025,.975]);assert np.allclose(ci,boot['gain_pp_percentile_95_interval'],rtol=0,atol=1e-12)
    passed=bool(contrasts['control']['gain_pp']>0 and sum(v>0 for v in contrasts['control']['fold_gains_pp'])>=2 and ci[0]>0 and contrasts['E01']['gain_pp']>=.5 and sum(v>0 for v in contrasts['E01']['fold_gains_pp'])>=2)
    assert passed==summary['criterion_met']
    result=dict(passed=True,criterion_met=passed,plan_sha256=sha(BACK/'plan.json'),recovery_plan_sha256=sha(BACK/'recovery-plan.json'),recovery_sources_verified=len(rp['sources']),recovery_cases=rp['cases'],historical_control_label_mismatches=0,files_verified=len(manifest['files']),sources_verified=len(p['source_hashes']),samples=62159,games=45,classes=classes,models=models,metrics=metrics,folds=summary['folds'],contrasts=contrasts,bootstrap_95_pp=ci.tolist(),incomplete_bootstrap_draws=missing,limitation='Local strict loading and native inner replay proofs checked; recovery predictions independently compared to historical inner predictions. No fresh complete local inference. Known development games.',official_validation_used=False,official_test_used=False)
    out=ROOT/'reports/GNN/G07/independent-check-20261102.json';out.write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(passed=True,criterion_met=passed,BA={k:v['balanced_accuracy']*100 for k,v in metrics.items()},contrasts=contrasts,ci=ci.tolist()),indent=2))
if __name__=='__main__':main()
