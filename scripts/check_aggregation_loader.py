"""Native CPU gate: real loaders, exact SUM control, MEAN equations and state."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))


def verify_mean_layers(model, batch):
    import torch
    import torch.nn.functional as F
    trace = []
    handles = [model.backbone.node_encoder.register_forward_hook(lambda m, a, out: trace.append(out.detach().clone()))]
    handles += [layer.register_forward_hook(lambda m, a, out: trace.append(out.detach().clone())) for layer in model.backbone.gcn_layers]
    with torch.inference_mode(): model(batch)
    for h in handles: h.remove()
    assert len(trace) == 21
    edges = batch['edge_index']; count = len(trace[0]); adjacency = trace[0].new_zeros((count, count))
    adjacency.index_put_((edges[1], edges[0]), trace[0].new_ones(edges.shape[1]), accumulate=True)
    degree = adjacency.sum(1, keepdim=True).clamp_min(1)
    maximum = 0.
    with torch.inference_mode():
        for i, layer in enumerate(model.backbone.gcn_layers):
            u = torch.relu(F.layer_norm(trace[i], (64,), layer.norm.weight, layer.norm.bias, layer.norm.eps))
            neighbors = (adjacency @ u) / degree
            aggregate = (1 + layer.conv.eps) * u + neighbors
            expected = trace[i] + layer.conv.nn(aggregate)
            maximum = max(maximum, float((expected-trace[i+1]).abs().max()))
            torch.testing.assert_close(expected, trace[i+1], rtol=1e-9, atol=1e-8)
    return maximum


def main(specification, output, osl_root):
    import numpy as np
    import torch
    import torch_geometric
    from aggregation_experiment import read_specification, PARENT_SHA
    from prepare_tracking_run import sha256
    from check_role_loader import state_hash, seeded
    from opensportslib.apis import ClassificationModel
    from opensportslib.core.utils.data import tracking_collate_fn
    from opensportslib.models.base.tracking import TrackingModel
    from gar_models.aggregation import build_model, configure_aggregation
    from gar_models.role_dataset import RoleTrackingDataset
    from gar_models.role_tables import RoleTables
    spec = read_specification(specification)
    if output.exists(): raise ValueError('Never overwrite technical integration evidence')
    assert subprocess.check_output(['git', '-C', str(osl_root), 'rev-parse', 'HEAD'], text=True).strip() == 'b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68'
    assert not subprocess.check_output(['git', '-C', str(osl_root), 'status', '--porcelain', '--untracked-files=no'], text=True).strip()
    torch.set_num_threads(1)
    parent_path = ROOT/'reports/GNN/G02/plan-2026-10-29.json'; assert sha256(parent_path) == PARENT_SHA
    parent = json.loads(parent_path.read_text())
    old_proof_path = Path(parent['integration']); assert sha256(old_proof_path) == parent['integration_sha256']
    old_proof = json.loads(old_proof_path.read_text()); assert old_proof['passed'] and not old_proof['training']
    cfg = ClassificationModel(config=str(old_proof_path.parent/'config.yaml')).config
    assert cfg.SYSTEM.device == 'cpu'
    tables = RoleTables(parent['role_audit'], parent['role_audit_sha256'])
    manifest = old_proof_path.parent/'train-technical.json'
    assert sorted(r['id'] for r in json.loads(manifest.read_text())['data']) == old_proof['selected_ids']
    checks = []; native_batches = {}
    for split in ['valid', 'train']:
        for variant in ['original', 'completed']:
            ds = RoleTrackingDataset(cfg, str(manifest), tables, variant, split)
            items = []
            for i in range(len(ds)):
                seeded(42+i); items.append(ds[i])
            batch = tracking_collate_fn(items)
            if split == 'valid': native_batches[variant] = tracking_collate_fn(items[:1])
            seeded(42); reference = TrackingModel(cfg, torch.device('cpu')).eval()
            seeded(42); control = build_model(cfg, torch.device('cpu'), 'sum').eval()
            seeded(42); candidate = build_model(cfg, torch.device('cpu'), 'mean').eval()
            initial = state_hash(reference)
            assert initial == state_hash(control) == state_hash(candidate) == parent['initial_state_sha256']
            assert sum(p.numel() for p in candidate.parameters()) == 180510
            with torch.inference_mode():
                a = reference(batch); b = control(batch); c = candidate(batch)
            assert torch.equal(a, b) and torch.isfinite(c).all() and not torch.equal(b, c)
            one = tracking_collate_fn(items[:1]); one = {k: v.double() if torch.is_tensor(v) and torch.is_floating_point(v) else v for k, v in one.items()}
            error = verify_mean_layers(candidate.double(), one)
            checks.append(dict(split=split, variant=variant, clips=len(ds), sum_logits_exact=True, mean_logits_finite=True,
                               all20_mean_layer_equations_passed=True, maximum_layer_error=error))
    checkpoint_checks = []
    for fold in range(3):
        for variant in ['original', 'completed']:
            run = Path(parent['run_root'])/'full'/f'fold-{fold}-{variant}'
            result = json.loads((run/'result.json').read_text()); checkpoint = Path(result['checkpoint'])
            assert result['complete'] and result['plan_sha256'] == PARENT_SHA and sha256(checkpoint) == result['checkpoint_sha256']
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            assert state['gar_model']['variant'] == variant and state['gar_model']['plan_sha256'] == PARENT_SHA
            original = TrackingModel(cfg, torch.device('cpu')).eval(); original.load_state_dict(state['state_dict'], strict=True)
            control = build_model(cfg, torch.device('cpu'), 'sum').eval(); control.load_state_dict(state['state_dict'], strict=True)
            with torch.inference_mode():
                assert torch.equal(original(native_batches[variant]), control(native_batches[variant]))
            checkpoint_checks.append(dict(fold=fold, variant=variant, checkpoint_sha256=sha256(checkpoint), strict_load=True, sum_logits_exact=True))
    source = json.loads(manifest.read_text())
    assert len({r['labels']['action']['label'] for r in source['data']}) == 10
    report = dict(passed=True, technical_only=True, training=False, specification_sha256=sha256(specification),
                  selected_ids=old_proof['selected_ids'], initial_state_sha256=parent['initial_state_sha256'],
                  parameters=180510, torch=str(torch.__version__), pyg=torch_geometric.__version__, checks=checks,
                  sum_checkpoint_reconstruction=checkpoint_checks, no_performance_scores=True,
                  official_validation_used=False, official_test_used=False)
    output.parent.mkdir(parents=True, exist_ok=True); output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--specification', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--osl-root', type=Path, required=True)
    a = p.parse_args(); main(a.specification.resolve(), a.output.resolve(), a.osl_root.resolve())
