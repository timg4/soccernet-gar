"""Native G07 pipeline and independent brute-force topology check; TRAIN only."""
from pathlib import Path
from copy import deepcopy
import json,sys,hashlib,math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import torch,yaml
from check_role_loader import state_hash,seeded
from prepare_tracking_run import sha256
from gar_models.opponent_edges import build_model

def brute(x,old):
    a=x.tolist();valid=[i for i,v in enumerate(a) if v[0]!=-2 and v[2]==0 and v[3:5] in ([1.,0.],[0.,1.]) and all(math.isfinite(t) for t in v[:2])]
    extra=set()
    for target in valid:
        candidates=sorted(( ((a[j][0]-a[target][0])*85)**2+((a[j][1]-a[target][1])*50)**2,j) for j in valid if a[j][3]!=a[target][3])
        if not candidates or candidates[0][0]>25+1e-5:continue
        if len(candidates)>1 and abs(candidates[0][0]-candidates[1][0])<=1e-8:continue
        extra.add((candidates[0][1],target))
    return set(map(tuple,old.T.tolist()))|extra

def main():
    from opensportslib.apis import ClassificationModel
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.models.base.tracking import TrackingModel
    from opensportslib.core.utils.data import tracking_collate_fn
    from gar_models.opponent_dataset import OpponentDataset
    from gar_models.role_tables import RoleTables
    torch.set_num_threads(1);parent=json.loads((ROOT/'reports/GNN/G02/plan-2026-10-29.json').read_text())
    protocol=json.loads(Path(parent['protocol_path']).read_text());source=Path(protocol['source']['path']);assert sha256(source)==protocol['source']['sha256']
    doc=json.loads(source.read_text());assert doc['hf_split']=='train'
    chosen={'train_053719','train_014627','train_006878','train_025108','train_000000'}
    for cls in sorted({r['labels']['action']['label'] for r in doc['data']}):chosen.add(min((r['id'] for r in doc['data'] if r['labels']['action']['label']==cls),key=lambda s:hashlib.sha256(s.encode()).hexdigest()))
    doc['data']=[r for r in doc['data'] if r['id'] in chosen]
    out=ROOT/'reports/GNN/G07';work=out/'native-integration-20261102';work.mkdir(parents=True,exist_ok=False)
    manifest=work/'technical-train.json';manifest.write_text(json.dumps(doc))
    config=yaml.safe_load((ROOT/'configs/upstream_tracking.yaml').read_text());config['SYSTEM']['device']='cpu';config['SYSTEM']['gpu']['count']=0
    for k in ['save_dir','log_dir','work_dir']:config['SYSTEM']['paths'][k]=str(work/k)
    for role in ['train','valid','test']:
        config['DATA']['common']['splits'][role]['annotation_path']=str(manifest);config['DATA']['common']['splits'][role]['source_path']=str(source.parent)
    path=work/'config.yaml';path.write_text(yaml.safe_dump(config,sort_keys=False));cfg=ClassificationModel(config=str(path)).config
    tables=RoleTables(parent['role_audit'],parent['role_audit_sha256']);proofs=[];total_changed=0
    for split in ['valid','train']:
        ref=build_dataset(cfg,str(manifest),None,split=split)
        datasets={mode:OpponentDataset(cfg,str(manifest),tables,mode,split) for mode in ['control','opponents']}
        items={mode:[] for mode in ['ref','control','opponents']};changed=0;added=0
        for i in range(len(ref)):
            seeded(42+i);a=ref[i];seeded(42+i);b=datasets['control'][i];seeded(42+i);c=datasets['opponents'][i]
            assert a['id']==b['id']==c['id'] and a['label']==b['label']==c['label']
            for ga,gb,gc in zip(a['graphs'],b['graphs'],c['graphs']):
                assert torch.equal(ga.x,gb.x) and torch.equal(ga.x,gc.x) and torch.equal(ga.edge_index,gb.edge_index)
                assert torch.equal(gc.edge_index[:,:ga.edge_index.shape[1]],ga.edge_index)
                assert set(map(tuple,gc.edge_index.T.tolist()))==brute(ga.x,ga.edge_index)
                extra=gc.edge_index[:,ga.edge_index.shape[1]:];changed+=int(extra.shape[1]>0);added+=extra.shape[1]
                assert all(int((extra[1]==j).sum())<=1 for j in range(len(gc.x)))
            for key,value in [('ref',a),('control',b),('opponents',c)]:items[key].append(value)
        batches={k:tracking_collate_fn(v) for k,v in items.items()};a,b,c=[batches[k] for k in ['ref','control','opponents']]
        for key in ['x','batch']:assert torch.equal(a[key],b[key]) and torch.equal(a[key],c[key])
        seeded(42);base=TrackingModel(cfg,torch.device('cpu'));assert state_hash(base)==parent['initial_state_sha256']
        seeded(42);control=build_model(cfg,torch.device('cpu'),'control');seeded(42);candidate=build_model(cfg,torch.device('cpu'),'opponents')
        assert state_hash(base)==state_hash(control)==state_hash(candidate)
        for training in [False,True]:
            base.train(training);control.train(training);candidate.train(training)
            seeded(123);expected=base(a);seeded(123);actual=control(b);seeded(123);new=candidate(c)
            torch.testing.assert_close(actual,expected,rtol=0,atol=0);assert torch.isfinite(new).all()
        for mode,m in [('control',control),('opponents',candidate)]:
            m.eval();m.zero_grad();m(batches[mode]).square().sum().backward();assert any(v.grad is not None and v.grad.abs().sum()>0 for v in m.parameters())
            file=work/f'{split}-{mode}.pt';torch.save(dict(state_dict=m.state_dict(),graph_mode=mode),file)
            state=torch.load(file,map_location='cpu',weights_only=True);loaded=build_model(cfg,torch.device('cpu'),state['graph_mode']);loaded.load_state_dict(state['state_dict'],strict=True);loaded.eval()
            with torch.inference_mode():torch.testing.assert_close(loaded(batches[mode]),m(batches[mode]),rtol=0,atol=0)
            assert sum(v.numel() for v in loaded.parameters())==180510
        total_changed+=changed;proofs.append(dict(split=split,clips=len(ref),changed_frames=changed,extra_edges=added,brute_force_topology_exact=True,features_exact=True,control_logits_exact_train_eval=True,strict_reload=True))
    assert total_changed>0
    report=dict(passed=True,selected_ids=sorted(chosen),checks=proofs,parameters=180510,base_initial_state_sha256=parent['initial_state_sha256'],radius_meters=5,maximum_extra_incoming_per_player=1,training=False,official_validation_used=False,official_test_used=False)
    (out/'integration-20261102.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
