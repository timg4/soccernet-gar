"""Train/select on inner games, replay, then assess one frozen checkpoint once."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import yaml

from analyze_tracking_run import evaluate, index_rows
from prepare_tracking_run import sha256
from prepare_grouped_validation import validate_protocol
from replay_tracking_validation import prepare_replay

SCRIPTS = Path(__file__).resolve().parent


def validate_run(run: Path) -> dict:
    audit = json.loads((run / 'manifest-audit.json').read_text())
    if audit.get('phase') not in ('internal_cv', 'internal_cv_smoke'):
        raise ValueError('Expected an internal grouped run')
    protocol_path = Path(audit['protocol_path'])
    if sha256(protocol_path) != audit['protocol_sha256']:
        raise ValueError('Frozen protocol changed')
    protocol = validate_protocol(protocol_path)
    fold = protocol['folds'][audit['fold']]
    for role in ('train', 'valid', 'assessment'):
        if audit[role] != fold['splits'][role]:
            raise ValueError('Run split differs from frozen protocol')
    config_path = run / 'config.yaml'
    if sha256(config_path) != audit['config_sha256']:
        raise ValueError('Config changed')
    config = yaml.safe_load(config_path.read_text())
    common = config['DATA']['common']
    for role in ('train', 'valid'):
        if Path(common['splits'][role]['annotation_path']).resolve() != Path(audit[role]['path']).resolve():
            raise ValueError('Training config does not use the audited inner split')
        if common['splits'][role]['source_path'] != protocol['media_source']:
            raise ValueError('Unexpected media source')
    if common['splits']['test'] != common['splits']['valid']:
        raise ValueError('Training-time test alias must use selection, never assessment')
    if common['data_root'] != protocol['data_root']:
        raise ValueError('Unexpected data root')
    if audit['selection_monitor'] not in protocol['variants']:
        raise ValueError('Unregistered monitor')
    expected_mode = 'min' if audit['selection_monitor'] == 'loss' else 'max'
    if config['TRAIN']['selection']['monitor'] != audit['selection_monitor'] or config['TRAIN']['selection']['mode'] != expected_mode:
        raise ValueError('Unexpected checkpoint selection')
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--osl-root', type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    audit = validate_run(run)
    if (run / 'result.json').exists() or (run / 'assessment').exists():
        raise ValueError('Run already started/completed; never overwrite assessment')
    subprocess.run([sys.executable, str(SCRIPTS / 'train_tracking.py'), '--run-dir', str(run),
                    '--osl-root', str(args.osl_root)], check=True)
    subprocess.run([sys.executable, str(SCRIPTS / 'replay_tracking_validation.py'), '--run-dir', str(run),
                    '--osl-root', str(args.osl_root)], check=True)
    replay = json.loads((run / 'validation-replay/replay-check.json').read_text())
    if replay['label_mismatches']:
        raise RuntimeError('Checkpoint does not reproduce its inner-selection predictions')
    # Freeze the selected checkpoint BEFORE loading any assessment examples.
    output = run / 'assessment'
    config, checkpoint, _, _ = prepare_replay(run, output)
    checkpoint_hash = sha256(checkpoint)
    assessment_path = Path(audit['assessment']['path'])
    output.mkdir(exist_ok=False)
    selection_record = {'checkpoint': str(checkpoint), 'checkpoint_sha256': checkpoint_hash,
                        'selected_using': 'inner selection games only',
                        'assessment_manifest_sha256': sha256(assessment_path),
                        'protocol_sha256': audit['protocol_sha256']}
    (output / 'frozen-checkpoint.json').write_text(json.dumps(selection_record, indent=2))
    config['DATA']['common']['splits']['test'] = deepcopy(config['DATA']['common']['splits']['valid'])
    config['DATA']['common']['splits']['test']['annotation_path'] = str(assessment_path)
    config_path = output / 'config.yaml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    from opensportslib.apis import ClassificationModel
    model = ClassificationModel(config=str(config_path))
    predictions = model.infer(test_set=str(assessment_path), weights=str(checkpoint),
                              use_ddp=False, use_wandb=False)
    if sha256(checkpoint) != checkpoint_hash:
        raise RuntimeError('Selected weights changed during assessment')
    annotations = json.loads(assessment_path.read_text())
    if set(index_rows(predictions)) != set(index_rows(annotations)):
        raise ValueError('Incomplete assessment predictions')
    (output / 'predictions.json').write_text(json.dumps(predictions, indent=2))
    report = dict(selection_record, phase=audit['phase'], fold=audit['fold'], seed=audit['seed'],
                  selection_monitor=audit['selection_monitor'], inner_replay_passed=True,
                  official_validation_used=False, official_test_used=False,
                  runner_sha256=sha256(Path(__file__)))
    if audit['phase'] == 'internal_cv':
        report['metrics'] = evaluate(annotations, predictions)
    else:
        report['smoke_predictions_checked'] = len(predictions['data'])
        report['note'] = 'Functional smoke only; assessment quality is intentionally not reported.'
    (output / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'metrics'}), flush=True)


if __name__ == '__main__':
    main()
