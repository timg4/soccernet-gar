"""Independent G08 descriptive metrics/bootstrap; no fitting or new inference."""
from pathlib import Path,PurePosixPath
import json,hashlib,zipfile
import numpy as np
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,balanced_accuracy_score
ROOT=Path(__file__).resolve().parents[1];BACK=ROOT/'runs/g08-evidence-20261103';OUT=ROOT/'reports/GNN/G08';ANALYSIS=OUT/'DESCRIPTIVE'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b):assert abs(float(a)-float(b))<1e-12,(a,b)
def main():
    manifest=read(BACK/'export-manifest.json');p=read(BACK/'plan.json');evidence=read(OUT/'independent-evidence-check-20261103.json')
    assert evidence['evidence_verified'] and evidence['files_verified']==94 and len(evidence['models'])==6
    assert sha(BACK/'plan.json')==manifest['plan_sha256']=='7013d6d4ad5ee8681890bf832e2893123843bb67f6dfa14c31e925d2a210c59e'
    for n,m in manifest['files'].items():assert sha(BACK/n)==m['sha256'] and (BACK/n).stat().st_size==m['bytes'],n
    with zipfile.ZipFile(BACK/'source.zip') as z:
        assert sha(BACK/'source.zip')==p['source_archive_sha256']
        for n,h in p['source_hashes'].items():assert sha(ROOT/n)==h==hashlib.sha256(z.read(n)).hexdigest(),n
    repair=read(BACK/'technical-repair.json')
    for n,h in repair['sources'].items():assert sha(ROOT/n)==sha(BACK/'technical'/n)==h,n
    ap=read(ANALYSIS/'plan-20261103.json');consent=read(OUT/'DESCRIPTIVE_APPROVAL.json');s=read(ANALYSIS/'summary-descriptive.json')
    assert sha(ANALYSIS/'plan-20261103.json')=='86be82afa72220e1f07e0d6d9e657a7cd2cab51ca1b793ca55a99ae144f2a46d'
    assert ap['evidence_manifest_sha256']==sha(BACK/'export-manifest.json') and ap['original_plan_sha256']==sha(BACK/'plan.json')
    assert ap['approval_sha256']==s['user_approval_sha256']==sha(OUT/'DESCRIPTIVE_APPROVAL.json')
    assert consent['approved'] is True and consent['scope']=='G08 existing six runs, descriptive only, no adoption or new fits'
    assert sha(ANALYSIS/'source-20261103.zip')==ap['source_archive_sha256']
    with zipfile.ZipFile(ANALYSIS/'source-20261103.zip') as z:
        for n,h in ap['analysis_sources'].items():assert sha(ROOT/n)==h==hashlib.sha256(z.read(n)).hexdigest(),n
    assert s['complete'] and s['exploratory_only'] and not s['automatic_adoption'] and not s['original_control_identity_met'] and not s['criterion_met']
    assert not s['official_validation_used'] and not s['official_test_used']
    protocol=read(BACK/'protocol.json');assert sha(BACK/'protocol.json')==p['protocol_sha256']
    assert sha(BACK/'source-train.json')==protocol['source']['sha256']
    doc=read(BACK/'source-train.json');assert doc['hf_split']=='train'
    index={r['id']:r for r in doc['data']};assert len(index)==len(doc['data'])==62159
    classes=sorted({r['labels']['action']['label'] for r in index.values()});assert len(classes)==10
    game=lambda r:str(r['metadata']['game_id']);assert len({game(r) for r in index.values()})==45
    for n,h in p['controls']['hashes'].items():
        path=PurePosixPath(n);target='controls/'+path.parent.name+'.npz' if path.name=='probabilities.npz' else ('controls/plan.json' if path.name.startswith('plan-') else 'controls/'+path.name)
        assert sha(BACK/target)==h
    reference=read(BACK/'controls/plan.json');modes=['uniform','attention','E01','G04']
    pooled={m:[] for m in modes};allids=[];ally=[];foldgains=[];identity=[]
    def metrics(y,guess,expected):
        cm=confusion_matrix(y,guess,labels=range(10));pr,re,f1,support=precision_recall_fscore_support(y,guess,labels=range(10),zero_division=0)
        assert expected['classes']==classes and expected['samples']==len(y) and expected['confusion_matrix']==cm.tolist()
        close(expected['balanced_accuracy'],re.mean());close(expected['accuracy'],np.mean(y==guess));close(expected['macro_f1'],f1.mean())
        for i,r in enumerate(expected['per_class']):
            assert r['label']==classes[i] and r['support']==int(support[i]) and r['correct']==int(cm[i,i]) and r['predicted']==int(cm[:,i].sum())
            for k,v in [('recall',re[i]),('precision',pr[i]),('f1',f1[i])]:close(r[k],v)
    for fold in range(3):
        sets=[];games=[]
        for role in ['train','valid','assessment']:
            path=BACK/f'manifests/fold-{fold}-{role}.json';assert sha(path)==protocol['folds'][fold]['splits'][role]['sha256']
            rows=read(path)['data'];ids={r['id'] for r in rows};gs={game(r) for r in rows}
            assert len(ids)==len(rows) and all(r==index[r['id']] for r in rows);sets.append(ids);games.append(gs)
        assert [len(g) for g in games]==[24,6,15] and set.union(*sets)==set(index)
        for i,j in [(0,1),(0,2),(1,2)]:assert not sets[i]&sets[j] and not games[i]&games[j]
        ids=sorted(sets[2]);assert not set(allids)&sets[2]
        y=np.array([classes.index(index[i]['labels']['action']['label']) for i in ids]);guesses={}
        for mode in ['uniform','attention']:
            folder=BACK/f's42-f{fold}-{mode}';r=read(folder/'result.json')
            model=next(v for v in evidence['models'] if v['fold']==fold and v['mode']==mode)
            assert sha(folder/'checkpoint.pt')==model['checkpoint_sha256'] and model['strict_loaded']
            assert r['replay']['passed'] and r['replay']['label_mismatches']==0 and r['replay']['max_confidence_difference']<=1e-6
            with np.load(folder/'probabilities.npz',allow_pickle=False) as z:
                native=z['classes'].tolist();order={sid:i for i,sid in enumerate(z['ids'].tolist())};assert sorted(native)==classes and len(order)==len(z['ids']) and set(order)==set(ids)
                v=z['probabilities'][[order[i] for i in ids]];assert v.shape==(len(ids),10) and v.dtype==np.float32 and np.isfinite(v).all() and v.min()>=0 and v.max()<=1 and np.allclose(v.sum(1),1,atol=1e-5)
                guesses[mode]=np.array([classes.index(native[k]) for k in v.argmax(1)])
        with np.load(BACK/f'controls/fold-{fold}.npz',allow_pickle=False) as z:
            native=z['classes'].tolist();order={sid:i for i,sid in enumerate(z['ids'].tolist())};assert len(order)==len(z['ids']) and set(order)==set(ids)
            priority=reference['folds'][fold]['models']['E01']['classes'];v=z['E01'][[order[i] for i in ids]][:,[native.index(c) for c in priority]]
            guesses['E01']=np.array([classes.index(priority[k]) for k in v.argmax(1)])
            components=np.stack([z[k][[order[i] for i in ids]][:,[native.index(c) for c in classes]].astype('float64') for k in ['E01','MEAN']])
            guesses['G04']=components.mean(0).argmax(1)
        mismatch=int(np.count_nonzero(guesses['uniform']!=guesses['E01']));expected=evidence['uniform_control_mismatches'][fold]
        assert mismatch==expected['mismatches']==s['identity_mismatches'][fold]['label_mismatches']
        assert s['identity_mismatches'][fold]['ids']==len(ids);identity.append(mismatch)
        for mode in modes:metrics(y,guesses[mode],s['folds'][fold]['metrics'][mode]);pooled[mode].extend(guesses[mode])
        foldgains.append({m:100*(balanced_accuracy_score(y,guesses['attention'])-balanced_accuracy_score(y,guesses[m])) for m in ['uniform','E01','G04']})
        allids.extend(ids);ally.extend(y)
    assert len(allids)==len(set(allids))==62159 and identity==[2141,2078,1666]
    y=np.array(ally);games=np.array([game(index[i]) for i in allids])
    for mode in modes:metrics(y,np.array(pooled[mode]),s['metrics'][mode])
    old=read(BACK/'controls/summary.json')
    for m,k in [('E01','E01'),('G04','mixture')]:close(s['metrics'][m]['balanced_accuracy'],old['pooled_oof_metrics'][k]['balanced_accuracy'])
    contrasts={}
    for base in ['uniform','E01','G04']:
        gain=100*(s['metrics']['attention']['balanced_accuracy']-s['metrics'][base]['balanced_accuracy']);close(gain,s['contrasts'][base]['gain_pp'])
        gains=[f[base] for f in foldgains];assert np.allclose(gains,s['contrasts'][base]['fold_gains_pp'],rtol=0,atol=1e-12)
        contrasts[base]=dict(gain_pp=gain,fold_gains_pp=gains)
    unique=sorted(set(games));support=np.array([[((games==g)&(y==c)).sum() for c in range(10)] for g in unique])
    correct={m:np.array([[((games==g)&(y==c)&(np.array(pooled[m])==c)).sum() for c in range(10)] for g in unique]) for m in ['uniform','attention']}
    rng=np.random.default_rng(20261103);draws=[];missing=0
    for _ in range(10000):
        counts=np.bincount(rng.choice(45,45,replace=True),minlength=45);den=counts@support
        if (den==0).any():missing+=1;continue
        draws.append(100*np.mean((counts@(correct['attention']-correct['uniform']))/den))
    boot=s['primary_bootstrap'];assert boot['incomplete_class_repeats']==missing and boot['seed']==20261103 and boot['repeats']==10000
    ci=np.quantile(draws,[.025,.975]) if missing<=100 else None
    if ci is None:assert boot['gain_pp_percentile_95_interval'] is None
    else:assert np.allclose(ci,boot['gain_pp_percentile_95_interval'],rtol=0,atol=1e-12)
    performance=bool(contrasts['uniform']['gain_pp']>0 and sum(g>0 for g in contrasts['uniform']['fold_gains_pp'])>=2 and ci is not None and ci[0]>0 and contrasts['E01']['gain_pp']>=.5 and sum(g>0 for g in contrasts['E01']['fold_gains_pp'])>=2)
    assert s['performance_criterion_met']==performance and not s['criterion_met'] and not s['original_control_identity_met']
    result=dict(passed=True,exploratory_only=True,criterion_met=False,performance_criterion_met=performance,original_control_identity_met=False,identity_mismatches=identity,samples=62159,games=45,classes=classes,files_verified=94,scientific_sources_verified=47,technical_sources_verified=5,analysis_sources_verified=len(ap['analysis_sources']),analysis_plan_sha256=sha(ANALYSIS/'plan-20261103.json'),summary_sha256=sha(ANALYSIS/'summary-descriptive.json'),approval_sha256=sha(OUT/'DESCRIPTIVE_APPROVAL.json'),prior_strict_model_evidence_sha256=sha(OUT/'independent-evidence-check-20261103.json'),metrics=s['metrics'],folds=s['folds'],contrasts=contrasts,bootstrap_95_pp=None if ci is None else ci.tolist(),incomplete_bootstrap_draws=missing,automatic_adoption=False,new_training=False,official_validation_used=False,official_test_used=False,limitation='Descriptive only: original control identity precondition failed; native GPU divergence cause not fully isolated. Known development games; no new inference.')
    (OUT/'independent-descriptive-check-20261103.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(passed=True,BA={m:100*s['metrics'][m]['balanced_accuracy'] for m in modes},contrasts=contrasts,ci=None if ci is None else ci.tolist(),performance_criterion_met=performance,criterion_met=False),indent=2))
if __name__=='__main__':main()
