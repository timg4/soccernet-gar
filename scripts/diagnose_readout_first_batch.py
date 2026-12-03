"""Fixed15TRAIN diagnostic: forward/backward/clipping only, no optimizer step."""
from pathlib import Path
from copy import deepcopy
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))

def main():
    import torch
    from torch.nn.functional import cross_entropy
    from opensportslib.apis import ClassificationModel
    from opensportslib.models.base.tracking import TrackingModel
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.core.utils.data import tracking_collate_fn
    from check_role_loader import seeded,state_hash
    from gar_models.node_readout import ReadoutTracking
    torch.set_num_threads(1)
    from gar_models.role_dataset import RoleTrackingDataset
    from gar_models.role_tables import RoleTables
    from torch.utils.data import DataLoader,WeightedRandomSampler
    from opensportslib.core.utils.seed import seed_worker
    from readout_experiment import validate
    run=Path('/data/fs201484/tg12829/sngar-runs/g08-readout-20261103-r1/full/s42-f0-uniform')
    audit,plan=validate(run);cfg=ClassificationModel(config=str(run/'config.yaml')).config
    tables=RoleTables(plan['role_audit'],plan['role_audit_sha256']);ds=RoleTrackingDataset(cfg,audit['train']['path'],tables,'original','train')
    g=torch.Generator().manual_seed(42)
    sampler=WeightedRandomSampler(ds.get_sample_weights(),num_samples=40000,replacement=True,generator=g)
    loader=DataLoader(ds,batch_size=32,sampler=sampler,num_workers=8,collate_fn=tracking_collate_fn,worker_init_fn=seed_worker,generator=g,drop_last=True,persistent_workers=True,prefetch_factor=4)
    iterator=iter(loader);b=next(iterator);iterator._shutdown_workers();del iterator,loader
    records=[]
    for training in [True]:
        seeded(42);base=TrackingModel(cfg,torch.device('cpu'));initial=state_hash(base)
        control=ReadoutTracking(deepcopy(base),'uniform');base.train(training);control.train(training)
        seeded(123);original=base(b);cross_entropy(original,b['labels']).backward();rng=torch.get_rng_state().clone()
        seeded(123);uniform=control(b);cross_entropy(uniform,b['labels']).backward();rng2=torch.get_rng_state().clone()
        before={k:v.grad.detach().clone() for k,v in base.named_parameters()}
        other={k:v.grad.detach().clone() for k,v in control.base.named_parameters()}
        pre_changed=[k for k in before if not torch.equal(before[k],other[k])]
        score_zero=bool(torch.count_nonzero(control.score.weight.grad)==0)
        n0=torch.nn.utils.clip_grad_norm_(base.parameters(),1.0)
        n1=torch.nn.utils.clip_grad_norm_(control.parameters(),1.0)
        changed=[k for k,v in base.named_parameters() if not torch.equal(v.grad,dict(control.base.named_parameters())[k].grad)]
        records.append(dict(training=training,initial_base_hash=initial,logits_exact=torch.equal(original,uniform),rng_exact=torch.equal(rng,rng2),gradients_changed_before_clipping=pre_changed,maximum_gradient_difference_before=max(float((before[k]-other[k]).abs().max()) for k in before),uniform_score_gradient_zero=score_zero,gradient_tensor_count_base=len(before),gradient_tensor_count_uniform=sum(v.grad is not None for v in control.parameters()),base_norm=float(n0),uniform_norm=float(n1),norm_difference=float(n1-n0),gradients_changed_after_clipping=changed,maximum_gradient_difference_after=max(float((v.grad-dict(control.base.named_parameters())[k].grad).abs().max()) for k,v in base.named_parameters())))
    out=ROOT/'reports/GNN/G08/control-first-batch-diagnosis-cpu-20261103.json';assert not out.exists()
    result=dict(device='cpu',torch=str(torch.__version__),clips=len(b['id']),sample_ids=list(b['id']),selection='Exactly first frozen fold0 weighted-sampler batch; seed42, no sampling search',forward_backward_only=True,optimizer_steps=0,training_fits=0,outer_predictions_used=False,official_validation_used=False,official_test_used=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),records=records)
    out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
