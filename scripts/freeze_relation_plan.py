"""Record the authorized R01 recipe, checked source and fixed E01 comparator."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import zipfile

from prepare_tracking_run import PROJECT_ROOT, sha256
from prepare_grouped_validation import validate_protocol


def freeze(protocol_path, integration_path, baseline_ledger, output):
    if output.exists() or output.with_suffix('.source.zip').exists():
        raise ValueError('Never overwrite a frozen experiment')
    protocol = validate_protocol(protocol_path)
    proof = json.loads(integration_path.read_text())
    if not proof['passed'] or proof['training_performed'] or not proof['original_graph_exact'] or not proof['native_ball_scaling_checked']:
        raise ValueError('Incomplete integration proof')
    counts = {r['variant']: r['parameters'] for r in proof['variants']}
    common = {r['common_state_sha256'] for r in proof['variants']}
    if counts != {'pointwise': 194749, 'temporal': 194750} or len(common) != 1:
        raise ValueError('Unexpected architectures/initialization')
    routing = Path(proof['train_routing'])
    if sha256(routing) != proof['train_routing_sha256']:
        raise ValueError('Changed routing')
    baseline = []
    for line in baseline_ledger.read_text().splitlines():
        run = Path(line)
        audit = json.loads((run / 'manifest-audit.json').read_text())
        if audit['selection_monitor'] != 'balanced_accuracy':
            continue
        report = json.loads((run / 'assessment/report.json').read_text())
        if (not report['inner_replay_passed'] or report['official_validation_used'] or report['official_test_used']
            or report['protocol_sha256'] != sha256(protocol_path)
            or sha256(Path(report['checkpoint'])) != report['checkpoint_sha256']):
            raise ValueError('Invalid registered E01 baseline')
        if audit['assessment'] != protocol['folds'][audit['fold']]['splits']['assessment']:
            raise ValueError('Different E01 fold roles')
        relatives = ['manifest-audit.json', 'assessment/report.json', 'assessment/predictions.json', 'validation-replay/replay-check.json']
        baseline.append({'fold': audit['fold'], 'run_dir': str(run),
            'report': str(run / 'assessment/report.json'), 'predictions': str(run / 'assessment/predictions.json'),
            'files_sha256': {str(run / rel): sha256(run / rel) for rel in relatives}})
    if len(baseline) != 3 or {b['fold'] for b in baseline} != set(range(3)):
        raise ValueError('Need exactly three fixed E01 assessment folds')
    relative_files = [
        'gar_models/relations.py', 'gar_models/relation_data.py', 'gar_models/data.py', 'gar_models/trajectory.py',
        'configs/upstream_tracking.yaml', 'scripts/check_relation_integration.py', 'scripts/prepare_relation_run.py',
        'scripts/run_relations.py', 'scripts/summarize_relations.py', 'scripts/freeze_relation_plan.py',
        'scripts/prepare_tracking_run.py', 'scripts/prepare_grouped_validation.py', 'scripts/analyze_tracking_run.py',
        'scripts/replay_tracking_validation.py', 'scripts/summarize_grouped_validation.py', 'scripts/train_tracking.py',
        'cluster/relations.sbatch', 'cluster/summarize_relations.sbatch', 'tests/test_relations.py', 'tests/test_relation_protocol.py']
    hashes = {name: sha256(PROJECT_ROOT / name) for name in relative_files}
    if any(hashes[name] != expected for name, expected in proof['code_sha256'].items()):
        raise ValueError('Integration proof refers to changed code')
    prior_plan = PROJECT_ROOT / 'reports/BALLFLAGS/plan-2026-10-26-r2.json'
    if sha256(prior_plan) != '13baa2465763890b98de143c240d48919977026a84db8d7827f3319e33ed1d3d':
        raise ValueError('Changed reference recipe record')
    recipe = deepcopy(json.loads(prior_plan.read_text())['training_recipe'])
    output.parent.mkdir(parents=True, exist_ok=True)
    archive = output.with_suffix('.source.zip')
    # Some copied reference files have Unix-epoch mtimes. Keep their bytes and
    # clamp archive metadata to ZIP's supported date range.
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, strict_timestamps=False) as bundle:
        for name in relative_files:
            bundle.write(PROJECT_ROOT / name, name)
    plan = {'experiment': 'R01', 'created': '2026-10-27',
        'authorization': 'User approved proceeding with R01 after reviewing its relation hypothesis, controls and proposed six-run assessment.',
        'question': 'Does temporal exchange within explicit ball-player/opponent relations improve ten-class OOF BA over a matched pointwise relation branch and existing E01?',
        'variants': ['pointwise', 'temporal'], 'model_seed': 42, 'parameters': counts,
        'common_initial_state_sha256': next(iter(common)),
        'grouped_protocol_path': str(protocol_path), 'grouped_protocol_sha256': sha256(protocol_path),
        'train_manifest_path': protocol['source']['path'], 'train_manifest_sha256': protocol['source']['sha256'],
        'routing_path': str(routing), 'routing_sha256': sha256(routing),
        'integration_path': str(integration_path), 'integration_sha256': sha256(integration_path),
        'implementation_sha256': hashes, 'source_archive': str(archive), 'source_archive_sha256': sha256(archive),
        'baseline_E01': sorted(baseline, key=lambda b: b['fold']), 'training_recipe': recipe,
        'architecture': 'Unchanged reference context and 128-64-10 fusion head. Pair features23, MLP23-32-32, then Conv32-95-32/kernel1 or Conv32-32-32/kernel3; valid max pooling then32-64. Five-frame temporal receptive field.',
        'input': 'Same sixteen original frames/eight features. All ball-to-player and both directions of all opponent pairs; identity routing only, no IDs as features, no source-quality flags, no distance/possession thresholds. Separate horizontal distance and height. Recompute identity displacements only between adjacent available observations.',
        'training_loop': 'Pinned TrackingTrainerClassification.train unchanged; only _forward_batch forwards aligned tensor. Original weighted sampler, generator42, loaders, loss, optimizer, scheduler, checkpoint selection and reset behavior retained.',
        'smoke': 'Fold0 only, deterministic SHA256(ID)-ordered first eight clips per class per role, one epoch and32 samples/class. Both variants must pass exact class replay and maxconf difference<=1e-6 before six full runs; no smoke scores for selection.',
        'primary': 'temporal minus pointwise pooled ten-class BA; all six full runs required',
        'bootstrap': {'repeats': 10000, 'seed': 20261031},
        'criterion': 'Temporal minus pointwise: pooled gain>0, at least2/3 positive folds, descriptive paired whole-game95%bootstrap lower>0. Additionally temporal minus existing E01 pooled>0 and at least2/3 positive folds. Report all classes and no automatic adoption.',
        'secondary': ['temporal minus E01 with full bootstrap', 'pointwise minus E01 with full bootstrap', 'all ten class counts/recalls', 'Macro-F1', 'accuracy', 'H100 time and peak memory'],
        'resources': {'full_runs': 6, 'gpus_per_run': 1, 'max_concurrent_gpus': 2, 'max_hours_per_full_run': 3, 'max_total_full_gpu_hours': 18},
        'inspection_afterwards': 'At most three official-train clips. PASS/TACKLE with complete ball: one pointwise-wrong/temporal-right, one pointwise-right/temporal-wrong, one both-right/all16ballVISIBLE. Minimum SHA256 of 20261101+ID within each existing category. State missing categories; deliberate diagnosis, not performance sample. No new videos.',
        'limitations': ['G01 games and previously viewed scenes are development evidence, not a fresh holdout.',
            'Fixed OOF bootstrap excludes adaptive research history and retraining uncertainty; folds share training games.',
            'Relation modeling is not claimed novel; this is a specific controlled inductive-bias test.',
            'No hard possession/contact labels; estimated coordinates remain uncertain.',
            'No official validation or test read; no search over splits, seeds, thresholds or temporal windows after outer results.'],
        'official_validation_used': False, 'official_test_used': False}
    with output.open('x') as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({'plan': str(output), 'plan_sha256': sha256(output),
        'source_archive_sha256': plan['source_archive_sha256'], 'parameters': counts}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol', 'integration', 'baseline-ledger', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    freeze(a.protocol.resolve(), a.integration.resolve(), a.baseline_ledger.resolve(), a.output.resolve())
