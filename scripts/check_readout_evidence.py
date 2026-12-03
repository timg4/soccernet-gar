"""Independent local G08 verifier; no fitting, no official valid/test reads."""
from pathlib import Path
from collections import Counter
import json,hashlib,sys,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import yaml
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,balanced_accuracy_score

BACK=ROOT/'runs/g08-evidence-20261103'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b):assert abs(float(a)-float(b))<1e-12,(a,b)
def main():
    import torch
    from diagnose_known_graph_layers import exact_classes,assemble
    torch.set_num_threads(1)
    manifest=read(BACK/'export-manifest.json');p=read(BACK/'plan.json')
    assert sha(BACK/'plan.json')==manifest['plan_sha256']=='7013d6d4ad5ee8681890bf832e2893123843bb67f6dfa14c31e925d2a210c59e'
    assert sha(BACK/'source.zip')==p['source_archive_sha256']=='2746c6171073e5ee3055e680131c313e95b5c786f6de39af3fc07c3492f02160'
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
    from pathlib import PurePosixPath
    from gar_models.node_readout import ReadoutTracking
    for name,h in p['controls']['hashes'].items():
        path=PurePosixPath(name)
        target='controls/'+path.parent.name+'.npz' if path.name=='probabilities.npz' else ('controls/plan.json' if path.name.startswith('plan-') else 'controls/'+path.name)
        assert sha(BACK/target)==h
    assert sha(BACK/'integration.json')==p['integration_sha256'] and read(BACK/'integration.json')['passed']
    reference=read(BACK/'controls/plan.json');scope,_,_=exact_classes()
    allids=[];initial=set();models=[];mismatches=[]
    for fold in range(3):
        truth={r['id']:r for r in splits[fold,'assessment']};ids=sorted(truth);predictions={}
        y=np.array([classes.index(truth[i]['labels']['action']['label']) for i in ids])
        for mode in ['uniform','attention']:
            folder=BACK/f's42-f{fold}-{mode}';r=read(folder/'result.json');a=read(folder/'manifest-audit.json');state=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True)
            assert r['complete'] and not r['probe'] and r['seed']==42 and r['fold']==fold and r['aggregation']==mode
            assert r['factory']==state['gar_model']['factory']=='gar_models.node_readout.build_model'
            assert state['gar_model']['aggregation']==mode and state['gar_model']['classes']==r['classes']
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
            assert state['monitor']=='balanced_accuracy' and state['mode']=='max' and all(torch.isfinite(v).all() for v in state['state_dict'].values())
            base_state={k.removeprefix('base.'):v for k,v in state['state_dict'].items() if k.startswith('base.')}
            base=assemble(scope,dict(state_dict=base_state));model=ReadoutTracking(base,mode)
            model.load_state_dict(state['state_dict'],strict=True);assert sum(v.numel() for v in model.parameters())==180574
            selection=read(folder/'native-selection-proof.json');raw=torch.load(folder/'native-checkpoint.pt',map_location='cpu',weights_only=True)
            assert selection['native_epoch']==state['epoch']==raw['epoch'] and abs(state['best_metric']-raw['best_metric'])<1e-12
            assert state['gar_model']['neighbour_aggregation']=='sum' and state['gar_model']['base_initial_state_sha256']=='9a795b8b16525e8b73862e1161f6204ca7fd66d130e99b00ac690e2d81d96d00'
            if mode=='uniform':assert torch.count_nonzero(state['state_dict']['score.weight'])==0
            hist=read(folder/'inner-history.json')['data'];hi={v['id']:v for v in hist};valid={v['id']:v for v in splits[fold,'valid']}
            assert len(hi)==len(hist)==len(valid) and hi.keys()==valid.keys()
            iy=[classes.index(valid[i]['labels']['action']['label']) for i in sorted(valid)];ip=[classes.index(hi[i]['labels']['action']['label']) for i in sorted(valid)]
            close(state['best_metric'],balanced_accuracy_score(iy,ip));initial.add(r['initial_state_sha256'])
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
            old=np.array([classes.index(c) for c in labels]);different=np.flatnonzero(predictions['uniform']!=old)
            mismatches.append(dict(fold=fold,ids=len(ids),mismatches=len(different),different_ids=[ids[i] for i in different],new_uniform_epoch=models[-2]['epoch']))
        allids.extend(ids)
    assert len(allids)==len(set(allids))==62159 and len(initial)==1
    repair=read(BACK/'technical-repair.json');assert sha(BACK/'technical-repair.json')=='29b4b20a14fac1117ef5506c3725b8af3595453c767d8f1c7c11fcb110ddbf6d'
    for n,h in repair['sources'].items():assert sha(ROOT/n)==sha(BACK/'technical'/n)==h,n
    result=dict(evidence_verified=True,performance_interpretation_authorized=False,summary_status='BLOCKED_CONTROL_IDENTITY',files_verified=len(manifest['files']),sources_verified=len(p['source_hashes']),technical_sources_verified=len(repair['sources']),samples=62159,games=45,classes=classes,models=models,uniform_control_mismatches=mismatches,outer_performance_metrics_computed=False,official_validation_used=False,official_test_used=False)
    target=ROOT/'reports/GNN/G08/independent-evidence-check-20261103.json';target.write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(evidence_verified=True,files=len(manifest['files']),samples=62159,uniform_control_mismatches=[dict(fold=m['fold'],mismatches=m['mismatches']) for m in mismatches],performance_metrics_computed=False),indent=2))
if __name__=='__main__':main()
