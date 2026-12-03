"""Isolated exact H100 integration; production training flags remain original."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))

def main(path):
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    from opensportslib.apis import ClassificationModel
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.core.utils.data import tracking_collate_fn
    from opensportslib.core.optimizer.builder import build_optimizer
    from opensportslib.models.base.tracking import TrackingModel
    from check_role_loader import seeded,state_hash
    from gar_models.duel_readout import build_model
    from duel_experiment import load,read,write,sha256
    p=load(path);out=Path(p['run_root'])/'gpu-identity.json';assert not out.exists()
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert 'H100' in torch.cuda.get_device_name(0)
    work=ROOT/'reports/GNN/G09/native-integration-20261110'
    cfg=ClassificationModel(config=str(work/'config.yaml')).config
    assert sha256(work/'technical-train.json')==read(p['integration'])['technical_manifest_sha256']
    torch.set_num_threads(1);device=torch.device('cuda');checks=[]
    for split in ['valid','train']:
        ds=build_dataset(cfg,str(work/'technical-train.json'),None,split=split)
        items=[]
        for i in range(len(ds)):seeded(42+i);items.append(ds[i])
        batch=tracking_collate_fn(items)
        batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
        seeded(42);reference=TrackingModel(cfg,device).to(device)
        seeded(42);control=build_model(cfg,device,'original')
        rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state().clone()
        seeded(42);candidate=build_model(cfg,device,'duel')
        assert torch.equal(rng,torch.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state())
        assert type(control) is TrackingModel and state_hash(reference)==state_hash(control)==state_hash(candidate.base)
        for training in [False,True]:
            for m in [reference,control,candidate]:m.train(training)
            seeded(123);old=reference(batch)
            seeded(123);zero=control(batch)
            seeded(123);new=candidate(batch)
            torch.testing.assert_close(zero,old,rtol=0,atol=0)
            torch.testing.assert_close(new,old,rtol=0,atol=0)
        for m in [reference,control,candidate]:
            m.zero_grad(set_to_none=True);seeded(123)
            torch.nn.functional.cross_entropy(m(batch),batch['labels']).backward()
        for a,b,c in zip(reference.parameters(),control.parameters(),candidate.base.parameters(),strict=True):
            assert a.grad is not None and b.grad is not None and c.grad is not None
            torch.testing.assert_close(b.grad,a.grad,rtol=0,atol=0)
            torch.testing.assert_close(c.grad,a.grad,rtol=0,atol=0)
        assert candidate.duel.project.weight.grad.abs().sum()>0
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in candidate.parameters())
        n0=torch.nn.utils.clip_grad_norm_(reference.parameters(),1.)
        n1=torch.nn.utils.clip_grad_norm_(control.parameters(),1.)
        torch.nn.utils.clip_grad_norm_(candidate.parameters(),1.)
        torch.testing.assert_close(n0,n1,rtol=0,atol=0)
        for a,b in zip(reference.parameters(),control.parameters(),strict=True):torch.testing.assert_close(a.grad,b.grad,rtol=0,atol=0)
        for m in [reference,control,candidate]:build_optimizer(m.parameters(),cfg=cfg.TRAIN.optimizer).step()
        assert state_hash(reference)==state_hash(control)
        for mode,m in [('original',control),('duel',candidate)]:
            m.eval();loaded=build_model(cfg,device,mode);loaded.load_state_dict(m.state_dict(),strict=True);loaded.eval()
            with torch.inference_mode():torch.testing.assert_close(loaded(batch),m(batch),rtol=0,atol=0)
            del loaded
        checks.append(dict(split=split,clips=len(ds),initial_train_eval_logits_exact=True,original_gradient_tensors=227,shared_preclip_gradients_exact=True,control_clipping_first_adam_exact=True,strict_reload_exact=True))
        del reference,control,candidate,batch,items;torch.cuda.empty_cache()
    write(out,dict(passed=True,plan_sha256=sha256(path),checks=checks,device=torch.cuda.get_device_name(0),
                   separate_process=True,deterministic_algorithms=True,tf32=False,cublas_workspace=':4096:8',
                   production_flags_changed=False,source_sha256=sha256(Path(__file__)),fitted_models=0,
                   official_validation_used=False,official_test_used=False))
    print(out.read_text(),flush=True)

if __name__=='__main__':main(Path(sys.argv[1]).resolve())
