"""Locally verify G09 native CPU evidence, original sources and strict models."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'runs/graph-diagnosis-20261030/dependencies'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    archive = ROOT / 'runs/g09-cpu-evidence-20261110.tar.gz'
    assert sha(archive) == '12933fbf9f6b1cab368f2add0e09de6e4b1c8ab83e5b24e95c231f4e2567ece3'
    out = ROOT / 'runs/g09-cpu-evidence-20261110'
    if not out.exists():
        with tarfile.open(archive) as tar:
            for member in tar.getmembers():
                assert not member.name.startswith('/') and '..' not in Path(member.name).parts
                assert member.name.startswith('reports/GNN/G09') and (member.isfile() or member.isdir())
            tar.extractall(out, filter='data')
    report = out / 'reports/GNN/G09'
    check = json.loads((report / 'integration-cpu-20261110.json').read_text())
    assert check['passed'] and check['fitted_models'] == 0 and check['device'] == 'cpu'
    assert not check['official_validation_used'] and not check['official_test_used']
    for name, value in check['implementation_sha256'].items():
        assert sha(ROOT/name) == value, name
    work = report / 'native-integration-20261110'
    manifest = work / 'technical-train.json'
    assert sha(manifest) == check['technical_manifest_sha256']
    doc = json.loads(manifest.read_text()); assert doc['hf_split'] == 'train'
    original = json.loads((ROOT / 'runs/g04-results-20261031/source-train.json').read_text())
    index = {r['id']:r for r in original['data']}
    assert set(r['id'] for r in doc['data']) == set(check['selected_ids']) and len(doc['data']) == 15
    assert all(r == index[r['id']] for r in doc['data'])
    assert len({r['labels']['action']['label'] for r in doc['data']}) == 10
    assert len(check['checks']) == 2
    for row in check['checks']:
        assert row['original_gradient_tensors'] == 227
        for key in ['native_original_loader_exact', 'initial_train_eval_logits_exact',
                    'shared_preclip_gradients_exact', 'control_clipping_and_first_adam_step_exact',
                    'candidate_extra_gradient_in_clip', 'strict_factory_reload_exact']:
            assert row[key], key
    import torch
    from diagnose_known_graph_layers import exact_classes, assemble
    from gar_models.duel_readout import DuelTracking
    torch.set_num_threads(1)
    scope, _, _ = exact_classes()
    models = []
    for split in ['valid', 'train']:
        for mode in ['original', 'duel']:
            path = work / f'{split}-{mode}.pt'
            saved = torch.load(path, map_location='cpu', weights_only=True)
            assert saved['mode'] == mode and saved['factory'] == 'gar_models.duel_readout.build_model'
            state = saved['state_dict']
            base_state = state if mode == 'original' else {k[5:]:v for k,v in state.items() if k.startswith('base.')}
            base = assemble(scope, dict(state_dict=base_state))
            model = base if mode == 'original' else DuelTracking(base)
            model.load_state_dict(state, strict=True)
            count = sum(p.numel() for p in model.parameters())
            assert count == (180510 if mode == 'original' else 182782)
            assert all(torch.isfinite(v).all() for v in model.state_dict().values())
            models.append(dict(path=path.relative_to(out).as_posix(), sha256=sha(path), mode=mode, parameters=count))
    proof = dict(passed=True, archive_sha256=sha(archive), native_report_sha256=sha(report/'integration-cpu-20261110.json'),
                 source_hashes=check['implementation_sha256'], original_train_rows_exact=True,
                 selected_train_ids=check['selected_ids'], classes=10, models=models,
                 local_strict_actual_class_load=True, new_forward_inference=False,
                 local_unit_tests=dict(tests=4, passed=True), native_context_unit_tests=dict(tests=3, passed=True),
                 native_technical_integration=True, fitted_models=0, official_validation_used=False, official_test_used=False,
                 limits='Local load/hash/schema check plus native technical assertions, not a training-performance estimate. Unit-test completion is recorded from the explicit successful commands in this session.')
    target = ROOT / 'reports/GNN/G09/independent-cpu-check-20261110.json'
    assert not target.exists(); target.write_text(json.dumps(proof, indent=2), encoding='utf-8')
    print(json.dumps(proof, indent=2))


if __name__ == '__main__':
    main()
