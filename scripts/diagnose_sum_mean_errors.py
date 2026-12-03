"""D09: fixed descriptive decomposition of existing G04/G05 development outputs."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/GNN/DIAGNOSE_2026-11-09'
G04=ROOT/'runs/g04-results-20261031';G05=ROOT/'runs/g05-results-20261102'
CLASSES=sorted(['PASS','HEADER','HIGH PASS','OUT','CROSS','THROW IN','SHOT','PLAYER SUCCESSFUL TACKLE','FREE KICK','GOAL'])
MODES=('SUM','MEAN','mixture')
TACKLE=CLASSES.index('PLAYER SUCCESSFUL TACKLE')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):Path(p).write_text(json.dumps(d,indent=2),encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def indexed(doc):
    rows=doc['data'];out={r['id']:r for r in rows};assert len(out)==len(rows)
    return out
def native_decisions(v,canonical,native):
    assert canonical==CLASSES and sorted(native)==canonical and len(set(native))==10
    columns=np.array([canonical.index(c) for c in native]);return columns[np.argmax(v[:,columns],axis=1)]
def metrics(y,p):
    cm=np.bincount(y*10+p,minlength=100).reshape(10,10);support=cm.sum(1);count=cm.sum(0);correct=cm.diagonal()
    assert (support>0).all();recall=correct/support
    precision=np.divide(correct,count,out=np.zeros(10,dtype=float),where=count>0);f1=2*correct/(support+count)
    return dict(samples=len(y),balanced_accuracy=float(recall.mean()),accuracy=float(correct.sum()/len(y)),macro_f1=float(f1.mean()),confusion_matrix=cm.tolist(),per_class=[dict(label=c,support=int(support[i]),correct=int(correct[i]),predicted=int(count[i]),recall=float(recall[i]),precision=float(precision[i]),f1=float(f1[i])) for i,c in enumerate(CLASSES)])
def decompose(y,p):
    output=[]
    for c,label in enumerate(CLASSES):
        mask=y==c;s=p['SUM']==c;m=p['MEAN']==c;mix=p['mixture']==c
        cohorts={}
        for name,test in [('both_correct',s&m),('SUM_only_correct',s&~m),('MEAN_only_correct',~s&m),('both_wrong',~s&~m)]:
            chosen=mask&test;cohorts[name]=dict(samples=int(chosen.sum()),mixture_correct=int((chosen&mix).sum()),mixture_destinations={CLASSES[i]:int((chosen&(p['mixture']==i)).sum()) for i in range(10)})
        lost=mask&s&~mix;rescued=mask&~s&mix
        loss=int(lost.sum());rescue=int(rescued.sum());n=int(mask.sum())
        assert rescue-loss==int((mask&mix).sum())-int((mask&s).sum())
        change=100*(rescue-loss)/n if n else None
        output.append(dict(label=label,support=n,cohorts=cohorts,lost_from_SUM=loss,rescued_from_SUM=rescue,net_correct=rescue-loss,recall_change_pp=change,overall_BA_change_pp=change/10 if change is not None else None,loss_destinations={CLASSES[i]:int((lost&(p['mixture']==i)).sum()) for i in range(10)},rescued_SUM_errors={CLASSES[i]:int((rescued&(p['SUM']==i)).sum()) for i in range(10)}))
    return output
def validate_expected(m,old):
    assert m['confusion_matrix']==old['confusion_matrix']
    for k in ['balanced_accuracy','accuracy','macro_f1']:
        if k in old:assert abs(m[k]-old[k])<=1e-12,(k,m[k],old[k])
    if 'per_class' in old:
        for a,b in zip(m['per_class'],old['per_class'],strict=True):
            for k in ['label','support','correct']:assert a[k]==b[k]
            for k in ['recall','precision','f1']:assert abs(a[k]-b[k])<=1e-12

def freeze():
    assert not REPORT.exists();REPORT.mkdir(parents=True)
    assert sha(G04/'plan.json')=='47571fd86f68618b6314c816827a31be572f4b34ee05810d54b4bf3971138743'
    assert sha(G05/'plan.json')=='a61929713b8e8471eb589e5de672a08a7acf035cebc0d9e8ccf946646a50b7e5'
    inputs={}
    for base in [G04,G05]:
        export=read(base/'export-manifest.json')
        # Bind every prior exported artifact, including original checkpoints and
        # replay/selection proofs, without re-running training or inference.
        for n,spec in export['files'].items():
            expected=spec if isinstance(spec,str) else spec['sha256'];path=base/n
            assert sha(path)==expected,n;inputs[str(path.relative_to(ROOT)).replace('\\','/')]=expected
        inputs[str((base/'export-manifest.json').relative_to(ROOT)).replace('\\','/')]=sha(base/'export-manifest.json')
    for name in ['reports/GNN/G04/independent-check-20261031.json','reports/GNN/G05/independent-check-20261102.json','scripts/diagnose_sum_mean_errors.py','tests/test_error_decomposition.py']:
        inputs[name]=sha(ROOT/name)
    protocol=dict(name='D09 saved-prediction diagnosis',authorization='User lets go on2026-11-09 to proposed TACKLE/SUM-MEAN diagnosis',seeds=[42,43,44],folds=[0,1,2],classes=CLASSES,models=list(MODES),inputs=inputs,scope='Existing G04/G05 outer assessment predictions on62159TRAIN clips/45known development games per seed. No fresh holdout.',analysis=['All10classes: support,TP,predicted,recall,precision,F1,confusion,BA/accuracy/MacroF1; eachfold and pooled within eachseed','Four correctness cohorts SUM/MEAN and mixture destinations; all10classes','SUM-correct mixture-wrong losses and SUM-wrong mixture-correct rescues, exact net-BA attribution; all10classes','True-TACKLE error destinations and false-positive origins; all3models/3seeds','Per-game TACKLE counts/recall differences, include zeros; all45games perseed','Unthresholded component probability/margin summaries for TACKLE loss/rescue/common-error cohorts','Per-ID error persistence across three seeds, separately for everyclass'],tie_policy='Individual components retain bound native class priority. Fixed50/50 fusion inFloat64, alphabetical ties.',inference=False,training=False,new_jobs=False,official_validation_used=False,official_test_used=False,threshold_weight_seed_search=False,new_videos=False,confidence_intervals=False,limits='Descriptive post-result diagnosis. Same45known development games repeated across seeds; never pool repetitions as independent clips. No causal architecture claims or success criterion.')
    write(REPORT/'plan.json',protocol);print(json.dumps(dict(plan=str(REPORT/'plan.json'),input_hashes=len(inputs),plan_sha256=sha(REPORT/'plan.json')),indent=2))

def analyze():
    plan=read(REPORT/'plan.json')
    for n,h in plan['inputs'].items():assert sha(ROOT/n)==h,n
    assert read(ROOT/'reports/GNN/G04/independent-check-20261031.json')['passed'] and read(ROOT/'reports/GNN/G05/independent-check-20261102.json')['passed']
    source=indexed(read(G04/'source-train.json'));assert sha(G04/'source-train.json')==sha(G05/'source-train.json')=='21f4696bf1d0ccc94457c2559de83befe2261b12fb8113fd690217f7f7c661ea'
    assert len(source)==62159 and len({str(r['metadata']['game_id']) for r in source.values()})==45
    ids=sorted(source);positions={s:i for i,s in enumerate(ids)};y=np.array([CLASSES.index(source[s]['labels']['action']['label']) for s in ids]);gs=np.array([str(source[s]['metadata']['game_id']) for s in ids]);games=sorted(set(gs))
    p04=read(G04/'plan.json');p05=read(G05/'plan.json');protocol=read(G05/'protocol.json')
    assert sha(G05/'protocol.json')==p05['protocol_sha256']
    old04=read(G04/'summary.json');old05=read(G05/'summary.json')
    results={};saved=dict(ids=np.array(ids),classes=np.array(CLASSES),truth=y,game_ids=gs);persistence={}
    for seed in [42,43,44]:
        allp={m:np.full(len(ids),-1,dtype=np.int64) for m in MODES};allv={m:np.full((len(ids),10),np.nan) for m in MODES};foldids=np.full(len(ids),-1,dtype=np.int64);folds=[]
        for fold in range(3):
            base=G04 if seed==42 else G05;role_ids={};role_games={}
            for role in ['train','valid','assessment']:
                path=base/f'fold-{fold}/manifests/{role}.json' if seed==42 else base/f'manifests/fold-{fold}-{role}.json'
                expected=p04['folds'][fold]['splits'][role] if seed==42 else protocol['folds'][fold]['splits'][role]
                assert sha(path)==expected['sha256'];rows=indexed(read(path));assert all(source[s]==r for s,r in rows.items())
                role_ids[role]=set(rows);role_games[role]={str(r['metadata']['game_id']) for r in rows.values()}
            assert [len(role_games[r]) for r in ['train','valid','assessment']]==[24,6,15]
            assert set.union(*role_ids.values())==set(source)
            for a,b in [('train','valid'),('train','assessment'),('valid','assessment')]:assert not role_ids[a]&role_ids[b] and not role_games[a]&role_games[b]
            chosen=sorted(role_ids['assessment']);dest=np.array([positions[s] for s in chosen]);assert (foldids[dest]==-1).all();foldids[dest]=fold
            vec={};pred={}
            for mode in ['SUM','MEAN']:
                if seed==42:
                    result=read(base/f'fold-{fold}/result.json');spec=p04['folds'][fold]['models']['E01' if mode=='SUM' else 'MEAN'];native=spec['classes']
                    path=base/f'fold-{fold}/probabilities.npz';assert sha(path)==result['probabilities_sha256']
                    replay=result['replay']['E01' if mode=='SUM' else 'MEAN'];assert replay['label_mismatches']==0 and replay['strict_load']
                    assert replay['checkpoint_sha256']==spec['checkpoint_sha256']
                else:
                    folder=base/f's{seed}-f{fold}-{mode.lower()}';result=read(folder/'result.json');native=result['classes'];path=folder/'probabilities.npz'
                    assert result['complete'] and not result['probe'] and result['aggregation']==mode.lower() and result['seed']==seed and result['fold']==fold
                    assert sha(path)==result['probabilities_sha256'] and result['replay']['passed'] and result['replay']['label_mismatches']==0
                assert not result['official_validation_used'] and not result['official_test_used']
                with np.load(path,allow_pickle=False) as z:
                    zids=z['ids'].tolist();order={s:i for i,s in enumerate(zids)};assert len(order)==len(zids) and set(zids)==set(chosen)
                    columns=z['classes'].tolist();assert sorted(columns)==CLASSES
                    raw=z['E01' if mode=='SUM' else 'MEAN'] if seed==42 else z['probabilities']
                    raw=raw[[order[s] for s in chosen]];v=raw[:,[columns.index(c) for c in CLASSES]].astype(np.float64)
                assert np.isfinite(v).all() and v.shape==(len(chosen),10) and (v>=0).all() and (v<=1).all() and np.abs(v.sum(1)-1).max()<=1e-5
                vec[mode]=v;pred[mode]=native_decisions(v,CLASSES,native)
            vec['mixture']=(vec['SUM']+vec['MEAN'])*.5;pred['mixture']=vec['mixture'].argmax(1)
            bymodel={mode:metrics(y[dest],pred[mode]) for mode in MODES}
            for mode in MODES:
                expected=next(r['metrics'] for r in old04['folds'] if r['fold']==fold and r['variant']==('E01' if mode=='SUM' else mode)) if seed==42 else old05['seeds'][str(seed)]['folds'][fold]['metrics'][mode.lower()]
                validate_expected(bymodel[mode],expected);allp[mode][dest]=pred[mode];allv[mode][dest]=vec[mode]
            folds.append(dict(fold=fold,games=15,samples=len(chosen),metrics=bymodel,decomposition=decompose(y[dest],pred)))
        assert (foldids>=0).all() and all((v>=0).all() for v in allp.values())
        pooled={mode:metrics(y,allp[mode]) for mode in MODES};decomp=decompose(y,allp)
        for mode in MODES:
            expected=old04['pooled_oof_metrics']['E01' if mode=='SUM' else mode] if seed==42 else old05['seeds'][str(seed)]['metrics'][mode.lower()]
            validate_expected(pooled[mode],expected);saved[f's{seed}_{mode}']=allp[mode]
        assert abs(sum(r['overall_BA_change_pp'] for r in decomp)-100*(pooled['mixture']['balanced_accuracy']-pooled['SUM']['balanced_accuracy']))<=1e-12
        pergame=[]
        for game in games:
            mask=gs==game;truth_t=mask&(y==TACKLE);n=int(truth_t.sum());correct={m:int((truth_t&(allp[m]==TACKLE)).sum()) for m in MODES};fp={m:int((mask&(y!=TACKLE)&(allp[m]==TACKLE)).sum()) for m in MODES}
            pergame.append(dict(game_id=game,fold=int(foldids[np.flatnonzero(mask)[0]]),tackle_support=n,tackle_correct=correct,tackle_false_positives=fp,mixture_minus_SUM_correct=correct['mixture']-correct['SUM'],mixture_minus_SUM_recall_pp=100*(correct['mixture']-correct['SUM'])/n if n else None))
        selected={'lost_from_SUM':(y==TACKLE)&(allp['SUM']==TACKLE)&(allp['mixture']!=TACKLE),'rescued_from_SUM':(y==TACKLE)&(allp['SUM']!=TACKLE)&(allp['mixture']==TACKLE),'both_components_wrong':(y==TACKLE)&(allp['SUM']!=TACKLE)&(allp['MEAN']!=TACKLE)}
        margins={}
        others=[i for i in range(10) if i!=TACKLE]
        for name,mask in selected.items():
            margins[name]=dict(samples=int(mask.sum()),modes={})
            for mode in MODES:
                v=allv[mode][mask];margins[name]['modes'][mode]=dict(mean_tackle_probability=float(v[:,TACKLE].mean()) if len(v) else None,median_tackle_vs_best_other_margin=float(np.median(v[:,TACKLE]-v[:,others].max(1))) if len(v) else None)
        tackle_errors={mode:{CLASSES[c]:int(((y==TACKLE)&(allp[mode]==c)).sum()) for c in range(10)} for mode in MODES}
        tackle_fp={mode:{CLASSES[c]:int(((y==c)&(allp[mode]==TACKLE)).sum()) for c in range(10) if c!=TACKLE} for mode in MODES}
        results[str(seed)]=dict(samples=len(ids),games=45,folds=folds,metrics=pooled,decomposition=decomp,tackle_destinations=tackle_errors,tackle_false_positive_origins=tackle_fp,tackle_per_game=pergame,tackle_margin_diagnostics=margins)
        persistence[seed]=allp
    stability=[]
    for c,label in enumerate(CLASSES):
        mask=y==c;pred=np.stack([persistence[s]['mixture'][mask] for s in [42,43,44]])
        n=(pred==c).sum(0);allwrong=(n==0)
        stablewrong=(pred==pred[0]).all(0)&allwrong
        stability.append(dict(label=label,support=int(mask.sum()),mixture_correct_seed_count_histogram={str(k):int((n==k).sum()) for k in range(4)},all_three_wrong_same_destination={CLASSES[i]:int((stablewrong&(pred[0]==i)).sum()) for i in range(10) if i!=c}))
    artifact=REPORT/'decisions.npz';assert not artifact.exists();np.savez_compressed(artifact,**saved)
    output=dict(complete=True,plan_sha256=sha(REPORT/'plan.json'),classes=CLASSES,seeds=results,cross_seed_stability=stability,decisions_sha256=sha(artifact),samples_per_seed=62159,unique_games=45,development_evidence=True,fresh_holdout=False,official_validation_used=False,official_test_used=False,new_training=False,new_inference=False)
    assert not (REPORT/'results.json').exists();write(REPORT/'results.json',output)
    print(json.dumps(dict(complete=True,report=str(REPORT/'results.json'),seeds={s:dict(BA={m:r['metrics'][m]['balanced_accuracy'] for m in MODES},TACKLE=next(d for d in r['decomposition'] if d['label']=='PLAYER SUCCESSFUL TACKLE'),TACKLE_wrong_destinations=r['tackle_destinations']['mixture']) for s,r in results.items()}),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['freeze','analyze']);a=p.parse_args()
    freeze() if a.command=='freeze' else analyze()
