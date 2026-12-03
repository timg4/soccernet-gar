"""Gate the six fixed G03 fits on both successful GPU smoke/replay checks."""
import argparse
import json
from pathlib import Path
import subprocess
from aggregation_experiment import read_plan, prepare, VARIANTS
from prepare_tracking_run import sha256


def main(plan_path):
    plan, _ = read_plan(plan_path); root = Path(plan['run_root']); proof_path = root/'smoke-proof.json'
    if proof_path.exists() or (root/'full').exists(): raise ValueError('Never duplicate G03 continuation')
    checks = []
    for variant in VARIANTS:
        result = json.loads((root/'smoke'/f'fold-0-{variant}'/'result.json').read_text())
        assert result['complete'] and result['phase'] == 'smoke' and result['variant'] == variant and result['aggregation'] == 'mean'
        assert result['parameters'] == 180510 and result['initial_state_sha256'] == plan['initial_state_sha256']
        assert result['plan_sha256'] == sha256(plan_path) and not result['outer_assessment_performed']
        assert not result['official_validation_used'] and not result['official_test_used']
        assert result['replay']['label_mismatches'] == 0 and result['replay']['max_confidence_difference'] <= 1e-6
        assert sha256(Path(result['checkpoint'])) == result['checkpoint_sha256']
        checks.append(result)
    proof_path.write_text(json.dumps(dict(passed=True, plan_sha256=sha256(plan_path), checks=checks), indent=2))
    runs = [prepare(plan_path, fold, variant, 'full') for fold in range(3) for variant in VARIANTS]
    ledger = root/'full-runs.txt'; ledger.write_text('\n'.join(map(str, runs))+'\n')
    jid = subprocess.check_output(['sbatch', '--parsable', '--account=p201484', '--array=0-5%2', '--output='+str(root/'full-%A_%a.out'),
                                   'cluster/aggregation.sbatch', str(ledger)], text=True).strip().split(';')[0]
    record = dict(plan_sha256=sha256(plan_path), full_array_job=jid, full_ledger=str(ledger), summary_job=None)
    (root/'full-jobs.json').write_text(json.dumps(record, indent=2))
    summary = subprocess.check_output(['sbatch', '--parsable', '--account=p201484', '--dependency=afterok:'+jid,
                                       '--output='+str(root/'summary-%j.out'), 'cluster/summarize_aggregation.sbatch', str(plan_path)], text=True).strip().split(';')[0]
    record['summary_job'] = summary; (root/'full-jobs.json').write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--plan', type=Path, required=True)
    main(p.parse_args().plan.resolve())
