"""Independent local binding of G03 plan/integration/archive to saved SUM controls."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'reports/GNN/G03'
OLD = ROOT/'runs/g02-results-20261029'


def read(path): return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    spec_path = FOLDER/'specification-r2.json'; spec = read(spec_path)
    plan_path = FOLDER/'plan-2026-10-30.json'; plan = read(plan_path)
    integration_path = FOLDER/'native-integration.json'; integration = read(integration_path)
    parent = read(OLD/'plan.json')
    assert sha(OLD/'plan.json') == plan['parent_plan_sha256'] == spec['parent_plan_sha256'] == 'a0cc81f4d663f7528ca1795cffce7536b2aa75d0dc033dd3c5d15fb5cd47145f'
    assert sha(spec_path) == plan['specification_sha256'] == integration['specification_sha256']
    assert sha(integration_path) == plan['integration_sha256']
    assert plan['experiment'] == 'G03' and plan['aggregation'] == 'mean'
    assert plan['implementation_sha256'] == spec['implementation_sha256']
    for name, expected in spec['implementation_sha256'].items(): assert sha(ROOT/name) == expected, name
    for name, expected in parent['implementation_sha256'].items(): assert spec['implementation_sha256'][name] == expected
    for key in ['training_recipe', 'initial_state_sha256', 'parameters', 'source_manifest_sha256', 'protocol_path_sha256', 'role_audit_sha256', 'role_artifacts_sha256']:
        assert plan[key] == parent[key], key
    assert plan['candidate_comparisons'] == ['original_mean_vs_original_sum', 'completed_mean_vs_original_sum']
    assert plan['bootstrap'] == {'repeats': 10000, 'seed': 20261030}
    assert plan['parameters'] == integration['parameters'] == 180510
    assert integration['passed'] and not integration['training'] and integration['no_performance_scores']
    assert integration['torch'] == '2.12.1+cu130' and integration['pyg'] == '2.8.1'
    assert not integration['official_validation_used'] and not integration['official_test_used']
    assert integration['initial_state_sha256'] == plan['initial_state_sha256']
    assert integration['selected_ids'] == read(OLD/'integration.json')['selected_ids']
    assert len(integration['checks']) == 4
    assert {(r['split'], r['variant']) for r in integration['checks']} == {(s,v) for s in ['train','valid'] for v in ['original','completed']}
    for r in integration['checks']:
        assert r['sum_logits_exact'] and r['mean_logits_finite'] and r['all20_mean_layer_equations_passed'] and r['maximum_layer_error'] <= 1e-8
        assert r['clips'] == len(integration['selected_ids']) == 17
    assert len(integration['sum_checkpoint_reconstruction']) == 6
    for r in integration['sum_checkpoint_reconstruction']:
        old = OLD/f"fold-{r['fold']}-{r['variant']}"
        assert r['strict_load'] and r['sum_logits_exact'] and r['checkpoint_sha256'] == sha(old/'selected-checkpoint.pt')
    prefix = '/data/fs201484/tg12829/sngar-runs/g02-roles-20261029-r1/'
    for native, expected in plan['control_artifacts_sha256'].items():
        assert native.startswith(prefix)
        tail = native[len(prefix):]
        if tail == 'summary.json': local = OLD/'summary.json'
        else:
            fields = Path(tail).parts; assert fields[0] == 'full'
            local = OLD/fields[1]/('selected-checkpoint.pt' if fields[2] == 'checkpoints' else str(Path(*fields[2:])))
        assert sha(local) == expected, native
    archive = FOLDER/'plan-2026-10-30.source.zip'; assert sha(archive) == plan['source_archive_sha256']
    with zipfile.ZipFile(archive) as z:
        for name, expected in spec['implementation_sha256'].items(): assert hashlib.sha256(z.read(name)).hexdigest() == expected
        assert z.read('reports/GNN/G03/specification-r2.json') == spec_path.read_bytes()
    resources = plan['resources']
    assert resources['full_runs'] == 6 and resources['max_concurrent_gpus'] == 2
    reserved = resources['full_runs']*resources['full_task_wall_seconds']+resources['smoke_wall_seconds']
    assert reserved <= resources['total_gpu_hours_cap']*3600 == 18*3600
    proof = dict(passed=True, specification_sha256=sha(spec_path), plan_sha256=sha(plan_path),
                 frozen_sources=len(spec['implementation_sha256']), reused_control_files=len(plan['control_artifacts_sha256']),
                 old_sum_models_strictly_reconstructed=6, real_loader_cases=17, native_mean_equation_checks=80,
                 initial_state_and_recipe_match_parent=True, maximum_initial_gpu_reservation_seconds=reserved,
                 two_candidate_intervals='97.5% each; nominal Bonferroni family coverage95%, descriptive development only',
                 performance_results_reviewed=False, official_validation_used=False, official_test_used=False)
    (FOLDER/'independent-preflight.json').write_text(json.dumps(proof, indent=2)); print(json.dumps(proof, indent=2))


if __name__ == '__main__': main()
