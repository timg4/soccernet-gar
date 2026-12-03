"""Independent D10 clock, raw-vector, max-pooling and analytic-head verification."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'reports/GNN/ZEITANKER_2026-11-09';E=ROOT/'runs/d10-anchor-evidence-20261109';DONE=E/'run/schema-continuation-r1'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def maximum_error(a,b):return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
def main():
    torch.set_num_threads(1)
    assert sha(E.with_suffix('.zip'))=='50bf9f98bcefb5a17133824c1239e3b9f49fd46300808ef6bdecb9a7f4ed69af'
    inventory=read(E/'evidence-manifest.json')
    for name,spec in inventory.items():assert sha(E/name)==spec['sha256'] and (E/name).stat().st_size==spec['bytes'],name
    p=read(E/'report/plan-20261109.json');assert sha(E/'report/plan-20261109.json')==sha(D/'plan-20261109.json')=='7ec9db1d784c2276cc305c7f0349e34bb761b33f92d2e0482ae8ca56370ccae5'
    for name,h in p['sources'].items():assert sha(E/'source'/name)==sha(ROOT/name)==h,name
    for meta in ['technical-path-repair-20261109.json','technical-schema-repair-20261109.json']:
        for name,h in read(E/'report'/meta)['technical_sources'].items():assert sha(E/'technical-source'/name)==sha(ROOT/name)==h
    selection=read(E/'report/selection.json');assert sha(E/'report/selection.json')==p['selection_sha256']
    source=read(E/'source-train.json');assert source['hf_split']=='train' and sha(E/'source-train.json')==p['source_manifest_sha256'];index={r['id']:r for r in source['data']}
    strata=defaultdict(list);technical={r['id'] for r in selection['technical']}
    for sid,row in index.items():
        if sid not in technical:strata[str(row['metadata']['game_id']),row['labels']['action']['label']].append(sid)
    expected=set()
    for ids in strata.values():expected.update(sorted(ids,key=lambda s:hashlib.sha256(('20261109-timeanchor:'+s).encode()).hexdigest())[:2])
    actual={r['id'] for r in selection['primary']};assert actual==expected and len(actual)==len(selection['primary'])==847
    assert len({r['game_id'] for r in selection['primary']})==45 and {r['label'] for r in selection['primary']}==set(p['classes'])
    g04=read(ROOT/'reports/GNN/G04/plan-20261031.json');assert sha(ROOT/'reports/GNN/G04/plan-20261031.json')==p['g04_plan_sha256']
    clocks=read(DONE/'clocks.json');records={r['id']:r for r in clocks['records']};assert len(records)==850 and not clocks['invalid_clock_ids'] and set(records)==actual|technical
    assert sha(DONE/'clocks.json')=='811b4a620917ca5ab64bbf1ca244c29998b80138aec7cc74196056bc466f691a'
    for r in clocks['records']:
        assert r['scope']==('technical' if r['id'] in technical else 'primary') and r['source_matches_original_G04_byte_audit']
        times=np.array(r['times_ms']);frames=np.array(r['frame_numbers']);anchor=index[r['id']]['metadata']['position_ms'];near=int(np.argmin(abs(times-anchor)))
        assert len(times)==len(frames)==16 and (np.diff(times)>0).all() and (np.diff(frames)>0).all()
        assert r['nearest_frame_1based']==near+1 and r['nearest_offset_ms']==float(times[near]-anchor)
        assert r['relative_times_ms']==(times-anchor).tolist() and r['time_intervals_ms']==np.diff(times).tolist() and r['frame_intervals']==np.diff(frames).tolist()
        assert r['within_documented_10ms']==bool(abs(times[near]-anchor)<=10)
        spec=g04['folds'][r['fold']];gs={role:set(spec['splits'][role]['game_ids']) for role in ['train','valid','assessment']}
        assert r['game_id'] in gs['assessment'] and not (gs['train']&gs['assessment']) and not (gs['valid']&gs['assessment'])
    result=read(DONE/'result.json');assert result['complete'] and result['plan_sha256']==sha(E/'report/plan-20261109.json')
    cases=read(DONE/'technical-check.json')['results']+result['models'];assert len(cases)==10
    sampled={m:{} for m in ['sum','mean']};verified=[];allmax={'logits':0.,'probabilities':0.,'gradient':0.}
    for case in cases:
        path=DONE/case['trace_file'];assert sha(path)==case['trace_sha256'] and case['original_class_mismatches']==0 and case['original_vector_max_delta']<=1e-5
        with np.load(path,allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
        ids=a['ids'].tolist();native=a['classes'].tolist();fold=case['fold'];name='E01' if case['mode']=='sum' else 'MEAN';spec=g04['folds'][fold]['models'][name]
        cp=ROOT/f'runs/g04-results-20261031/components/fold-{fold}-{name}/checkpoint.pt';assert sha(cp)==spec['checkpoint_sha256']==case['checkpoint_sha256']
        state=torch.load(cp,map_location='cpu',weights_only=True)['state_dict'];h=hashlib.sha256()
        for n,v in state.items():h.update(n.encode());h.update(v.contiguous().numpy().tobytes())
        assert h.hexdigest()==case['state_hash_before']==case['state_hash_after']
        assert a['frame_embeddings'].shape==(len(ids),16,64) and a['position_encoding'].shape==(1,16,64)
        assert native==spec['classes'] and len(ids)==len(set(ids))==case['ids']
        assert all(records[s]['scope']==case['scope'] and records[s]['fold']==fold for s in ids)
        with np.load(ROOT/f'runs/g04-results-20261031/fold-{fold}/probabilities.npz',allow_pickle=False) as z:
            previous=z[name].copy();oldorder={s:i for i,s in enumerate(z['ids'].tolist())};canonical=z['classes'].tolist()
        aligned=previous[[oldorder[s] for s in ids]][:,[canonical.index(c) for c in native]]
        assert np.array_equal(aligned.argmax(1),a['probabilities'].argmax(1));replay=maximum_error(aligned,a['probabilities']);assert replay==case['original_vector_max_delta']
        assert replay<=1e-5 and all(np.isfinite(v).all() for k,v in a.items() if k not in ['ids','classes'])
        for start in range(0,len(ids),32):
            stop=min(start+32,len(ids));sl=slice(start,stop)
            z=torch.from_numpy(a['frame_embeddings'][sl])+torch.from_numpy(a['position_encoding']);pooled,first=z.max(1)
            assert np.array_equal(first.numpy(),a['first_winner'][sl]);ties=z==pooled[:,None,:];counts=ties.sum(1)
            assert np.array_equal(counts.numpy(),a['tie_counts'][sl])
            fractions=(ties.double()/counts[:,None,:]).mean(2).numpy();assert maximum_error(fractions,a['fractional_pool_share'][sl])<=1e-12
            pre=F.linear(pooled,state['head.classifier.1.weight'],state['head.classifier.1.bias']);hidden=pre.relu();logits=F.linear(hidden,state['head.classifier.4.weight'],state['head.classifier.4.bias'])
            ld=maximum_error(logits.numpy(),a['logits'][sl]);pd=maximum_error(logits.softmax(-1).numpy(),a['probabilities'][sl]);assert ld<=1e-5 and pd<=1e-5
            allmax['logits']=max(allmax['logits'],ld);allmax['probabilities']=max(allmax['probabilities'],pd)
            # Independent analytic derivative of Linear→ReLU→Linear, followed
            # by actual first-winner routing. No reuse of the traced autograd helper.
            truth=torch.tensor([native.index(index[s]['labels']['action']['label']) for s in ids[start:stop]])
            prediction=torch.from_numpy(a['probabilities'][sl].argmax(1))
            for label,targets in [('truth',truth),('predicted',prediction)]:
                pool_gradient=(state['head.classifier.4.weight'][targets]*(pre>0))@state['head.classifier.1.weight']
                expected_mass=np.zeros((stop-start,16),dtype=np.float32)
                for j in range(stop-start):np.add.at(expected_mass[j],first[j].numpy(),pool_gradient[j].abs().numpy())
                error=maximum_error(expected_mass,a[label+'_absolute_logit_gradient_by_frame'][sl]);assert error<=1e-5,(case['trace_file'],label,error);allmax['gradient']=max(allmax['gradient'],error)
        assert np.allclose(a['fractional_pool_share'].sum(1),1,atol=1e-12,rtol=0)
        if case['scope']=='primary':
            for i,s in enumerate(ids):
                assert s not in sampled[case['mode']]
                sampled[case['mode']][s]=dict(id=s,label=index[s]['labels']['action']['label'],game_id=str(index[s]['metadata']['game_id']),fold=fold,correct=native[int(a['probabilities'][i].argmax())]==index[s]['labels']['action']['label'],pool_share=a['fractional_pool_share'][i],truth_mass=a['truth_absolute_logit_gradient_by_frame'][i],predicted_mass=a['predicted_absolute_logit_gradient_by_frame'][i])
        verified.append(dict(scope=case['scope'],fold=fold,mode=case['mode'],samples=len(ids),checkpoint_sha256=case['checkpoint_sha256'],raw_vectors_replayed=True,state_hash_unchanged=True,first_maxima_and_ties_recomputed=True,analytic_gradients_verified=True))
    assert all(set(v)==actual for v in sampled.values())
    summaries=[]
    for mode,lookup in sampled.items():
        for fold in [None,0,1,2]:
            for label in [None]+p['classes']:
                for quality in ['all','correct','wrong']:
                    rows=[r for r in lookup.values() if (fold is None or r['fold']==fold) and (label is None or r['label']==label) and (quality=='all' or r['correct']==(quality=='correct'))]
                    item=dict(mode=mode,fold=fold,label=label,decisions=quality,clips=len(rows),games=len({r['game_id'] for r in rows}))
                    item['pool_share_mean']=np.stack([r['pool_share'] for r in rows]).mean(0).tolist() if rows else None
                    for measure in ['truth_mass','predicted_mass']:
                        values=[r[measure]/r[measure].sum() for r in rows if r[measure].sum()>0]
                        item[measure+'_zero_rows']=int(sum(r[measure].sum()==0 for r in rows))
                        item[measure+'_normalized_mean']=np.stack(values).mean(0).tolist() if values else None
                    summaries.append(item)
    primary=[r for r in clocks['records'] if r['scope']=='primary'];offset=np.array([abs(r['nearest_offset_ms']) for r in primary])
    clocksummary=dict(clips=847,games=45,classes=10,nearest_frame_histogram=dict(Counter(str(r['nearest_frame_1based']) for r in primary)),offset_abs_ms_quantiles=dict(zip(['min','median','p95','max'],np.quantile(offset,[0,.5,.95,1]).tolist())),outside_10ms=sum(not r['within_documented_10ms'] for r in primary),class_supports=dict(Counter(r['label'] for r in primary)),selection_not_population_estimate=True)
    proof=dict(passed=True,evidence_files_verified=len(inventory),frozen_sources_verified=len(p['sources']),plan_sha256=sha(E/'report/plan-20261109.json'),archive_sha256=sha(E.with_suffix('.zip')),native_result_sha256=sha(DONE/'result.json'),clock_audit=clocksummary,trace_checks=verified,independent_numeric_max_errors=allmax,descriptive_group_summaries=summaries,known_development_games=True,model_performance_not_estimated=True,parameter_updates=0,checker_sha256=sha(Path(__file__)),limits='Analytic local head/mass verification uses Torch2.14.1CPU versus native2.12.1. Fixed absolute1e-5 numeric bound, exact IDs/indices/tie counts and ≤1e-12 pool fractions. Pool choice and logit sensitivity are not causal importance or contact evidence.')
    target=D/'independent-check-20261109.json';assert not target.exists();target.write_text(json.dumps(proof,indent=2),encoding='utf-8')
    display=[]
    for mode in ['sum','mean']:
        s=next(s for s in summaries if s['mode']==mode and s['fold'] is None and s['label'] is None and s['decisions']=='all');display.append(dict(mode=mode,pool_fraction_frame9=s['pool_share_mean'][8],predicted_logit_gradient_fraction_frame9=s['predicted_mass_normalized_mean'][8],gradient_peak_frame=int(np.argmax(s['predicted_mass_normalized_mean']))+1))
    print(json.dumps(dict(passed=True,clock_audit=clocksummary,trace_count=len(verified),max_errors=allmax,descriptive_all_sample=display),indent=2))
if __name__=='__main__':main()
