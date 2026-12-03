"""Native actual-loader/model integration before G06 freeze. TRAIN only."""
from pathlib import Path
from copy import deepcopy
import json,sys,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import torch,yaml
from check_role_loader import state_hash,seeded
from prepare_tracking_run import sha256
from gar_models.geometry_gate import GeometryTracking,edge_features,build_model

def main():
    from opensportslib.apis import ClassificationModel
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.models.base.tracking import TrackingModel
    from opensportslib.core.utils.data import tracking_collate_fn
    from gar_models.role_dataset import RoleTrackingDataset
    from gar_models.role_tables import RoleTables
    torch.set_num_threads(1)
    parent=json.loads((ROOT/'reports/GNN/G02/plan-2026-10-29.json').read_text())
    protocol=json.loads(Path(parent['protocol_path']).read_text());source=Path(protocol['source']['path'])
    assert sha256(source)==protocol['source']['sha256']
    doc=json.loads(source.read_text());assert doc['hf_split']=='train'
    chosen={'train_053719','train_014627','train_006878','train_025108','train_000000'}
    for cls in sorted({r['labels']['action']['label'] for r in doc['data']}):
        chosen.add(min((r['id'] for r in doc['data'] if r['labels']['action']['label']==cls),key=lambda sid:hashlib.sha256(sid.encode()).hexdigest()))
    doc['data']=[r for r in doc['data'] if r['id'] in chosen]
    out=ROOT/'reports/GNN/G06';work=out/'native-integration-20261102';work.mkdir(parents=True,exist_ok=False)
    manifest=work/'technical-train.json';manifest.write_text(json.dumps(doc))
    config=yaml.safe_load((ROOT/'configs/upstream_tracking.yaml').read_text());config['SYSTEM']['device']='cpu';config['SYSTEM']['gpu']['count']=0
    for k in ['save_dir','log_dir','work_dir']:config['SYSTEM']['paths'][k]=str(work/k)
    for role in ['train','valid','test']:
        config['DATA']['common']['splits'][role]['annotation_path']=str(manifest)
        config['DATA']['common']['splits'][role]['source_path']=str(source.parent)
    path=work/'config.yaml';path.write_text(yaml.safe_dump(config,sort_keys=False));cfg=ClassificationModel(config=str(path)).config
    tables=RoleTables(parent['role_audit'],parent['role_audit_sha256']);proofs=[]
    for split in ['valid','train']:
        reference=build_dataset(cfg,str(manifest),None,split=split);actual=RoleTrackingDataset(cfg,str(manifest),tables,'original',split)
        old=[];new=[]
        for i in range(len(reference)):
            seeded(42+i);a=reference[i];seeded(42+i);b=actual[i]
            assert a['id']==b['id'] and a['label']==b['label']
            for ga,gb in zip(a['graphs'],b['graphs']):assert torch.equal(ga.x,gb.x) and torch.equal(ga.edge_index,gb.edge_index)
            old.append(a);new.append(b)
        a=tracking_collate_fn(old);b=tracking_collate_fn(new)
        for k in ['x','edge_index','batch']:assert torch.equal(a[k],b[k])
        # Real parser output and its augmentations are the geometry source.
        e=edge_features(b['x'],b['edge_index'],'geometry');assert len(e)==b['edge_index'].shape[1]
        for axis in [0,1]:
            flipped=dict(b);flipped['x']=b['x'].clone();flipped['x'][:,axis]*=-1
            transformed=edge_features(flipped['x'],b['edge_index'],'geometry')
            torch.testing.assert_close(transformed[:,2],e[:,2]);torch.testing.assert_close(transformed[:,axis],-e[:,axis])
        seeded(42);base=TrackingModel(cfg,torch.device('cpu'));assert state_hash(base)==parent['initial_state_sha256']
        control=GeometryTracking(deepcopy(base),'zero');candidate=GeometryTracking(deepcopy(base),'geometry')
        assert state_hash(control)==state_hash(candidate)
        for training in [False,True]:
            for m in [base,control,candidate]:m.train(training)
            seeded(123);expected=base(a)
            seeded(123);zero=control(b)
            seeded(123);geo=candidate(b)
            torch.testing.assert_close(zero,expected,rtol=0,atol=0);torch.testing.assert_close(geo,expected,rtol=0,atol=0)
        for mode,m in [('zero',control),('geometry',candidate)]:
            m.eval();m.zero_grad();m(b).square().sum().backward();assert m.gate[-1].weight.grad.abs().sum()>0 or m.gate[-1].bias.grad.abs().sum()>0
            file=work/f'{split}-{mode}.pt';torch.save(dict(state_dict=m.state_dict(),factory='gar_models.geometry_gate.build_model',mode=mode),file)
            state=torch.load(file,map_location='cpu',weights_only=True);loaded=build_model(cfg,torch.device('cpu'),state['mode']);loaded.load_state_dict(state['state_dict'],strict=True);loaded.eval()
            with torch.inference_mode():torch.testing.assert_close(loaded(b),m(b),rtol=0,atol=0)
            assert sum(p.numel() for p in loaded.parameters())==180591
        proofs.append(dict(split=split,clips=len(new),loader_exact=True,eval_and_training_initial_logits_exact=True,strict_checkpoint_reload=True,gate_gradients=True,flip_units_checked=True))
    result=dict(passed=True,selected_ids=sorted(chosen),checks=proofs,parameters=180591,base_initial_state_sha256=parent['initial_state_sha256'],
        source_manifest_sha256=sha256(source),implementation_sha256={n:sha256(ROOT/n) for n in ['scripts/check_geometry_integration.py','gar_models/geometry_gate.py']},training=False,official_validation_used=False,official_test_used=False)
    (out/'integration-20261102.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
