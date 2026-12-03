"""G09 native CPU gate on 15 already fixed TRAIN examples, all ten classes."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))


def main():
    import torch
    import yaml
    from opensportslib.apis import ClassificationModel
    from opensportslib.datasets.builder import build_dataset
    from opensportslib.models.base.tracking import TrackingModel
    from opensportslib.core.utils.data import tracking_collate_fn
    from opensportslib.core.optimizer.builder import build_optimizer
    from check_role_loader import seeded, state_hash
    from prepare_tracking_run import sha256
    from gar_models.duel_readout import build_model
    from gar_models.role_tables import RoleTables
    from gar_models.role_dataset import RoleTrackingDataset

    torch.set_num_threads(1)
    osl = Path('/data/fs201484/tg12829/software/opensportslib-gar')
    assert subprocess.check_output(['git', '-C', str(osl), 'rev-parse', 'HEAD'], text=True).strip() == 'b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68'
    assert not subprocess.check_output(['git', '-C', str(osl), 'status', '--porcelain', '--untracked-files=no'], text=True).strip()
    parent = json.loads((ROOT / 'reports/GNN/G02/plan-2026-10-29.json').read_text())
    protocol = json.loads(Path(parent['protocol_path']).read_text())
    source = Path(protocol['source']['path'])
    assert sha256(source) == protocol['source']['sha256'] == '21f4696bf1d0ccc94457c2559de83befe2261b12fb8113fd690217f7f7c661ea'
    doc = json.loads(source.read_text()); assert doc['hf_split'] == 'train'
    chosen = json.loads((ROOT / 'reports/GNN/G08/integration-20261103.json').read_text())['selected_ids']
    doc['data'] = [r for r in doc['data'] if r['id'] in chosen]
    assert len(doc['data']) == len(chosen) == 15
    assert len({r['labels']['action']['label'] for r in doc['data']}) == 10
    work = ROOT / 'reports/GNN/G09/native-integration-20261110'
    work.mkdir(parents=True, exist_ok=False)
    manifest = work / 'technical-train.json'; manifest.write_text(json.dumps(doc))
    cfgdoc = yaml.safe_load((ROOT / 'configs/upstream_tracking.yaml').read_text())
    cfgdoc['SYSTEM']['device'] = 'cpu'; cfgdoc['SYSTEM']['gpu']['count'] = 0
    for key in ['save_dir', 'log_dir', 'work_dir']:
        cfgdoc['SYSTEM']['paths'][key] = str(work / key)
    # All split aliases point to the same explicit TRAIN-only technical subset.
    for role in ['train', 'valid', 'test']:
        cfgdoc['DATA']['common']['splits'][role]['annotation_path'] = str(manifest)
        cfgdoc['DATA']['common']['splits'][role]['source_path'] = str(source.parent)
    config = work / 'config.yaml'; config.write_text(yaml.safe_dump(cfgdoc, sort_keys=False))
    cfg = ClassificationModel(config=str(config)).config
    tables = RoleTables(parent['role_audit'], parent['role_audit_sha256'])
    proofs = []
    for split in ['valid', 'train']:
        native = build_dataset(cfg, str(manifest), None, split=split)
        ds = RoleTrackingDataset(cfg, str(manifest), tables, 'original', split)
        items = []
        for i in range(len(ds)):
            seeded(42+i); original = native[i]
            seeded(42+i); actual = ds[i]
            assert original['id'] == actual['id'] and original['label'] == actual['label']
            for a, b in zip(original['graphs'], actual['graphs'], strict=True):
                assert torch.equal(a.x, b.x) and torch.equal(a.edge_index, b.edge_index)
            items.append(actual)
        batch = tracking_collate_fn(items)
        seeded(42); reference = TrackingModel(cfg, torch.device('cpu'))
        assert state_hash(reference) == parent['initial_state_sha256']
        seeded(42); control = build_model(cfg, torch.device('cpu'), 'original')
        assert type(control) is TrackingModel and state_hash(control) == state_hash(reference)
        assert len(list(control.parameters())) == 227
        rng = torch.get_rng_state().clone()
        # Candidate must preserve the post-initialization RNG state as well.
        seeded(42); candidate = build_model(cfg, torch.device('cpu'), 'duel')
        assert torch.equal(rng, torch.get_rng_state())
        assert state_hash(candidate.base) == state_hash(reference)
        assert sum(p.numel() for p in candidate.parameters()) == 182782
        for training in [False, True]:
            for m in [reference, control, candidate]: m.train(training)
            seeded(123); expected = reference(batch)
            seeded(123); actual = control(batch)
            seeded(123); extended = candidate(batch)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(extended, expected, rtol=0, atol=0)
        for m in [reference, control, candidate]: m.zero_grad(set_to_none=True)
        for m in [reference, control, candidate]:
            seeded(123)
            torch.nn.functional.cross_entropy(m(batch), batch['labels']).backward()
        for (_, a), (_, b), (_, c) in zip(reference.named_parameters(), control.named_parameters(), candidate.base.named_parameters(), strict=True):
            assert a.grad is not None and b.grad is not None and c.grad is not None
            torch.testing.assert_close(b.grad, a.grad, rtol=0, atol=0)
            torch.testing.assert_close(c.grad, a.grad, rtol=0, atol=0)
        assert candidate.duel.project.weight.grad.abs().sum() > 0
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in candidate.parameters())
        original_norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.)
        control_norm = torch.nn.utils.clip_grad_norm_(control.parameters(), 1.)
        candidate_norm = torch.nn.utils.clip_grad_norm_(candidate.parameters(), 1.)
        torch.testing.assert_close(control_norm, original_norm, rtol=0, atol=0)
        for a, b in zip(reference.parameters(), control.parameters(), strict=True):
            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
        for m in [reference, control, candidate]:
            optimizer = build_optimizer(m.parameters(), cfg=cfg.TRAIN.optimizer); optimizer.step()
        assert state_hash(reference) == state_hash(control)
        assert candidate.duel.project.weight.abs().sum() > 0
        for mode, model in [('original', control), ('duel', candidate)]:
            model.eval()
            state = dict(state_dict=model.state_dict(), mode=mode, factory='gar_models.duel_readout.build_model')
            target = work / f'{split}-{mode}.pt'; torch.save(state, target)
            saved = torch.load(target, map_location='cpu', weights_only=True)
            loaded = build_model(cfg, torch.device('cpu'), saved['mode'])
            loaded.load_state_dict(saved['state_dict'], strict=True); loaded.eval()
            with torch.inference_mode():
                torch.testing.assert_close(loaded(batch), model(batch), rtol=0, atol=0)
        proofs.append(dict(split=split, native_original_loader_exact=True, initial_train_eval_logits_exact=True,
                           shared_preclip_gradients_exact=True, original_gradient_tensors=227,
                           control_clipping_and_first_adam_step_exact=True, candidate_extra_gradient_in_clip=True,
                           preclip_norm_original=float(original_norm), preclip_norm_candidate=float(candidate_norm),
                           strict_factory_reload_exact=True))
    result = dict(passed=True, device='cpu', selected_ids=chosen, all10classes=True,
                  parameters=dict(original=180510, duel=182782, added=2272), checks=proofs,
                  source_manifest_sha256=sha256(source), technical_manifest_sha256=sha256(manifest),
                  implementation_sha256={name:sha256(ROOT/name) for name in [
                      'gar_models/duel_readout.py', 'scripts/check_duel_integration.py', 'tests/test_duel_readout.py']},
                  fitted_models=0, diagnostic_optimizer_steps_per_split_per_model=1,
                  official_validation_used=False, official_test_used=False,
                  limits='Technical integration, not evidence of improved classification or verified possession/contact.')
    target = work.parent / 'integration-cpu-20261110.json'; assert not target.exists()
    target.write_text(json.dumps(result, indent=2)); print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
