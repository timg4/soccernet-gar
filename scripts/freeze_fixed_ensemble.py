"""Freeze E02: exactly one 50/50 E01 + temporal-R01 probability ensemble."""
import argparse
import json
from pathlib import Path
import sys
import zipfile
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_tracking_run import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('Never overwrite a frozen ensemble plan')
    rpath = ROOT / 'reports/RELATIONEN/plan-2026-10-27-r3.json'
    assert sha256(rpath) == 'c7780151a31a5833fdaa753df652b8d76cfd05b21dc504806b2dd82350fdb836'
    rplan = json.loads(rpath.read_text())
    protocol_path = Path(rplan['grouped_protocol_path'])
    assert sha256(protocol_path) == rplan['grouped_protocol_sha256']
    protocol = json.loads(protocol_path.read_text())
    ledger = ROOT / 'reports/RELATIONEN/full-runs-2026-10-27-r3.txt'
    temporal = {}
    for line in ledger.read_text().splitlines():
        run = Path(line); result = json.loads((run / 'result.json').read_text())
        if result['variant'] == 'temporal':
            temporal[result['fold']] = run
    assert set(temporal) == {0, 1, 2}
    folds = []
    for f in protocol['folds']:
        fold = f['fold']; models = {}
        for name, run in [('E01', Path(next(b['run_dir'] for b in rplan['baseline_E01'] if b['fold'] == fold))),
                          ('temporal', temporal[fold])]:
            report = json.loads((run / 'assessment/report.json').read_text())
            checkpoint = Path(report['checkpoint'])
            assert sha256(checkpoint) == report['checkpoint_sha256']
            assert report['inner_replay_passed'] and not report['official_validation_used'] and not report['official_test_used']
            assert report['assessment_manifest_sha256'] == f['splits']['assessment']['sha256']
            saved = checkpoint.parent / 'config.yaml'
            classes = yaml.safe_load(saved.read_text())['DATA']['common']['classes']
            assert len(classes) == len(set(classes)) == 10
            models[name] = dict(run_dir=str(run), checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                                config=str(run / 'config.yaml'), config_sha256=sha256(run / 'config.yaml'),
                                checkpoint_config=str(saved), checkpoint_config_sha256=sha256(saved), classes=classes,
                                previous_predictions=str(run / 'assessment/predictions.json'),
                                previous_predictions_sha256=sha256(run / 'assessment/predictions.json'))
        for role, entry in f['splits'].items():
            assert sha256(Path(entry['path'])) == entry['sha256']
        folds.append(dict(fold=fold, splits=f['splits'], models=models))
    extra = ['gar_models/fixed_ensemble.py', 'scripts/freeze_fixed_ensemble.py', 'scripts/infer_fixed_ensemble.py',
             'scripts/summarize_fixed_ensemble.py', 'scripts/check_fixed_ensemble.py', 'tests/test_fixed_ensemble.py',
             'cluster/fixed_ensemble.sbatch', 'cluster/summary_fixed_ensemble.sbatch',
             'gar_models/submission_tracking.py', 'gar_models/submission_io.py', 'scripts/infer_submission_e01.py']
    implementation = dict(rplan['implementation_sha256'])
    for name in extra:
        implementation[name] = sha256(ROOT / name)
    for name, expected in rplan['implementation_sha256'].items():
        assert sha256(ROOT / name) == expected, name
    archive = a.output.with_suffix('.source.zip')
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, strict_timestamps=False) as z:
        for name in implementation:
            z.write(ROOT / name, name)
    plan = dict(experiment='E02', created='2026-10-29',
                authorization='User approved the recommendation to test a fixed 50/50 E01 + temporal R01 ensemble.',
                weights={'E01': .5, 'temporal': .5}, training=False, calibration=False, learned_gate=False,
                primary='Pooled ten-class balanced accuracy: fixed ensemble minus E01.',
                criterion='Pooled gain>0, at least2/3 positive folds and paired whole-game95%bootstrap lower>0; report no automatic adoption.',
                bootstrap={'repeats': 10000, 'seed': 20261029},
                canonical_classes=sorted(folds[0]['models']['E01']['classes']),
                arithmetic='Per-example equal arithmetic mean of full softmax vectors promoted to float64 after class alignment; argmax ties by canonical class order.',
                top1_replay='Both components must reproduce all historical OOF classes exactly and max confidence difference<=1e-5 (CPU versus original GPU); otherwise no ensemble quality report.',
                scope='Only original official TRAIN, all45 G01 development games; no official valid/test inputs, labels, rules or leaderboard selection.',
                exclusions='No search over weights, temperatures, seeds, classes, thresholds, folds or gates. No role overlay or extra videos.',
                resources={'device': 'cpu', 'fold_jobs': 3, 'max_concurrent_jobs': 2, 'cores_per_job': 8, 'seconds_per_fold_job': 600, 'summary_seconds': 600, 'gpu_hours': 0},
                execution={'torch_threads': 4, 'loader_workers': 4, 'batch_size': 32, 'seed': 42},
                source_manifest=rplan['train_manifest_path'], source_manifest_sha256=rplan['train_manifest_sha256'],
                r01_plan=str(rpath), r01_plan_sha256=sha256(rpath),
                routing_path=rplan['routing_path'], routing_sha256=rplan['routing_sha256'],
                protocol_path=str(protocol_path), protocol_sha256=sha256(protocol_path),
                osl_revision='b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68', folds=folds,
                implementation_sha256=implementation, source_archive=str(archive), source_archive_sha256=sha256(archive),
                limitations=['Hypothesis proposed after R01 and selected clip inspection; G01 is development evidence, not independent confirmation.',
                            'Fixed-prediction game bootstrap excludes training and adaptive research uncertainty; folds share training games.',
                            'Saved softmax is uncalibrated; neither a fixed nor learned mixture is guaranteed to improve BA.'],
                official_validation_used=False, official_test_used=False)
    a.output.write_text(json.dumps(plan, indent=2))
    print(json.dumps(dict(plan=str(a.output), sha256=sha256(a.output), source_archive_sha256=sha256(archive), folds=3, new_training=False), indent=2))


if __name__ == '__main__':
    main()
