"""D01/G04 final pair: actual TRAIN integration, including native optimizer step."""
from pathlib import Path
from copy import deepcopy
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from prepare_tracking_run import sha256
REPORT=ROOT/'reports/DELIVERY/G04'

def check(device_name):
    import torch,yaml
    from opensportslib.apis import ClassificationModel
    from opensportslib.models.base.tracking import TrackingModel
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.core.utils.data import tracking_collate_fn
    from opensportslib.core.optimizer.builder import build_optimizer
    from torch_geometric.nn.aggr import MeanAggregation
    from gar_models.aggregation import configure_aggregation
    from gar_models.submission_tracking import LabelBlindTrackingDataset
    from infer_submission_e01 import blind_collate
    from check_role_loader import seeded,state_hash
    torch.set_num_threads(1);device=torch.device(device_name)
    source=Path('/data/fs201484/tg12829/sngar-runs/E01-s42-wZxQCGEc/config.yaml')
    assert sha256(source)=='0e4d9234512e852e04971f69cb350c043eebd53b38e314ac3c1ecafc0d3fccd4'
    work=REPORT/'native-integration-20261103'
    if device_name=='cpu':
        work.mkdir(parents=True,exist_ok=False)
        cfgdoc=yaml.safe_load(source.read_text());manifest_source=Path(cfgdoc['DATA']['common']['splits']['train']['annotation_path']);doc=json.loads(manifest_source.read_text());assert doc['hf_split']=='train'
        chosen=json.loads((ROOT/'reports/GNN/G08/integration-20261103.json').read_text())['selected_ids']
        doc['data']=[r for r in doc['data'] if r['id'] in chosen];assert len(doc['data'])==15
        assert len({r['labels']['action']['label'] for r in doc['data']})==10
        manifest=work/'technical-train.json';manifest.write_text(json.dumps(doc))
        blind=deepcopy(doc);blind['data']=[dict(id=r['id'],inputs=r['inputs']) for r in doc['data']]
        (work/'unlabeled-train.json').write_text(json.dumps(blind))
        cfgdoc['SYSTEM']['device']='cpu';cfgdoc['SYSTEM']['gpu']['count']=0
        for k in ['log_dir','save_dir','work_dir']:cfgdoc['SYSTEM']['paths'][k]=str(work/k)
        for role in ['train','valid','test']:cfgdoc['DATA']['common']['splits'][role]['annotation_path']=str(manifest);cfgdoc['DATA']['common']['splits'][role]['source_path']=str(manifest_source.parent)
        (work/'config.yaml').write_text(yaml.safe_dump(cfgdoc,sort_keys=False))
    cfg=ClassificationModel(config=str(work/'config.yaml')).config
    dataset=build_dataset(cfg,str(work/'technical-train.json'),None,split='valid')
    items=[dataset[i] for i in range(len(dataset))];batch=tracking_collate_fn(items)
    blind=LabelBlindTrackingDataset(cfg,str(work/'unlabeled-train.json'),split='test');bb=blind_collate([blind[i] for i in range(len(blind))])
    for k in ['x','edge_index','batch']:assert torch.equal(batch[k],bb[k]),k
    batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
    checks=[]
    for reduction in ['sum','mean']:
        seeded(42);reference=TrackingModel(cfg,device).to(device)
        assert state_hash(reference)=='9a795b8b16525e8b73862e1161f6204ca7fd66d130e99b00ac690e2d81d96d00'
        rng=torch.get_rng_state().clone();actual=configure_aggregation(deepcopy(reference),reduction);assert torch.equal(rng,torch.get_rng_state())
        if reduction=='mean':
            for layer in reference.backbone.gcn_layers:layer.conv.aggr='mean';layer.conv.aggr_module=MeanAggregation()
        assert sum(p.numel() for p in actual.parameters())==180510 and len(list(actual.parameters()))==len(list(reference.parameters()))==227
        assert state_hash(actual)==state_hash(reference)
        for training in [False,True]:
            reference.train(training);actual.train(training)
            seeded(123);old=reference(batch);seeded(123);new=actual(batch);torch.testing.assert_close(new,old,rtol=0,atol=0)
        reference.zero_grad(set_to_none=True);actual.zero_grad(set_to_none=True)
        seeded(123);torch.nn.functional.cross_entropy(reference(batch),batch['labels']).backward();rng=torch.get_rng_state().clone()
        seeded(123);torch.nn.functional.cross_entropy(actual(batch),batch['labels']).backward();assert torch.equal(rng,torch.get_rng_state())
        for a,b in zip(reference.parameters(),actual.parameters(),strict=True):
            assert a.grad is not None and b.grad is not None;torch.testing.assert_close(a.grad,b.grad,rtol=0,atol=0)
        n0=torch.nn.utils.clip_grad_norm_(reference.parameters(),1.0);n1=torch.nn.utils.clip_grad_norm_(actual.parameters(),1.0);torch.testing.assert_close(n0,n1,rtol=0,atol=0)
        for a,b in zip(reference.parameters(),actual.parameters(),strict=True):torch.testing.assert_close(a.grad,b.grad,rtol=0,atol=0)
        op0=build_optimizer(reference.parameters(),cfg=cfg.TRAIN.optimizer);op1=build_optimizer(actual.parameters(),cfg=cfg.TRAIN.optimizer);op0.step();op1.step()
        assert state_hash(reference)==state_hash(actual)
        actual.eval();snapshot={k:v.detach().clone() for k,v in actual.state_dict().items()}
        seeded(42);loaded=configure_aggregation(TrackingModel(cfg,device),reduction).to(device);loaded.load_state_dict(snapshot,strict=True);loaded.eval()
        with torch.inference_mode():torch.testing.assert_close(loaded(batch),actual(batch),rtol=0,atol=0)
        checks.append(dict(reduction=reduction,initial_logits_exact_train_eval=True,parameters=180510,gradient_tensors=227,gradients_exact=True,clipping_exact=True,first_adam_step_exact=True,strict_reload_exact=True))
    result=dict(passed=True,device=device_name,clips=len(dataset),all10classes=True,projected_inputs_exact=True,checks=checks,no_unused_trainable_parameters=True,optimizer_diagnostic_steps_per_model=1,training_fits=0,source_config_sha256=sha256(source),technical_manifest_sha256=sha256(work/'technical-train.json'),source_sha256=sha256(Path(__file__)),official_validation_used=False,official_test_used=False)
    target=REPORT/f'integration-{device_name}-20261103.json';assert not target.exists();target.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':check(sys.argv[1])
