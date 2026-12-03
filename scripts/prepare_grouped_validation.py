"""Freeze match-disjoint train/selection/assessment folds from official train only."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
import sklearn
import yaml

from prepare_tracking_run import CLASSES, PROJECT_ROOT, prepare, read_manifest, sha256

SPLIT_SEED = 20261025
MODEL_SEED = 42


def create_protocol(source: Path, output: Path) -> dict:
    source, output = source.resolve(), output.resolve()
    if any(output.glob('*')):
        raise ValueError('Protocol directory must be empty')
    document = json.loads(source.read_text())
    if document.get('hf_split') != 'train':
        raise ValueError('Only the official training manifest may define these folds')
    _, source_audit = read_manifest(source)
    rows = document['data']
    labels = np.array([r['labels']['action']['label'] for r in rows])
    games = np.array([str(r['metadata']['game_id']) for r in rows])
    dummy = np.zeros((len(rows), 1))
    if len(set(games)) < 15:
        raise ValueError('At least fifteen games required')
    folds = []
    outer_cv = StratifiedGroupKFold(3, shuffle=True, random_state=SPLIT_SEED)
    # The first inner fold is fixed in advance; no seed or fold score search.
    for number, (development, assessment) in enumerate(outer_cv.split(dummy, labels, games)):
        inner = StratifiedGroupKFold(5, shuffle=True, random_state=SPLIT_SEED + 1 + number)
        training, selection = next(inner.split(dummy[development], labels[development], games[development]))
        indices = {'train': development[training], 'valid': development[selection], 'assessment': assessment}
        fold = {'fold': number, 'splits': {}}
        for split, index in indices.items():
            subset = [rows[int(i)] for i in index]
            if {r['labels']['action']['label'] for r in subset} != CLASSES:
                raise ValueError(f'Fixed fold {number}/{split} misses classes; revise protocol explicitly')
            path = output / f'fold-{number}' / split / f'{split}.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = deepcopy(document)
            payload.update(data=subset, internal_role=split, source_hf_split='train')
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
            _, fold['splits'][split] = read_manifest(path)
        folds.append(fold)
    protocol = {
        'version': 1, 'purpose': 'internal grouped assessment, never official challenge test',
        'source': source_audit, 'data_root': str(source.parent.parent),
        'media_source': str(source.parent), 'source_hf_split': 'train',
        'splitter': 'StratifiedGroupKFold outer=3, first inner fold of 5',
        'split_seed': SPLIT_SEED, 'model_seed': MODEL_SEED, 'sklearn_version': sklearn.__version__,
        'variants': ['loss', 'balanced_accuracy'], 'folds': folds,
        'decision': 'positive pooled OOF BA gain and positive gain in at least 2 of 3 folds; report uncertainty before adoption',
        'uncertainty': 'paired game-cluster bootstrap on pooled OOF predictions; no seed/split search',
        'budget': {'max_epochs': 100, 'samples_per_class_per_epoch': 4000, 'runs': 6, 'max_concurrent_gpus': 2},
        'official_validation_used': False, 'official_test_used': False,
        'limitations': ['Architecture ideas already informed by prior official validation results.',
                       'Outer results become development evidence once inspected; no claim of an untouched final test.',
                       'Outer models share training games; folds are not statistically independent.'],
    }
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    validate_protocol(output / 'protocol.json')
    return protocol


def validate_protocol(path: Path) -> dict:
    protocol = json.loads(path.read_text())
    source = Path(protocol['source']['path'])
    if sha256(source) != protocol['source']['sha256']:
        raise ValueError('Source manifest changed')
    document = json.loads(source.read_text())
    if document.get('hf_split') != 'train' or protocol['source_hf_split'] != 'train':
        raise ValueError('Official train only')
    source_rows = {r['id']: r for r in document['data']}
    all_assessment = set()
    for fold in protocol['folds']:
        used_ids, used_games = set(), set()
        for role in ('train', 'valid', 'assessment'):
            report = fold['splits'][role]
            manifest = Path(report['path'])
            ids, actual = read_manifest(manifest)
            if actual != report:
                raise ValueError('Fold manifest changed')
            games = set(actual['game_ids'])
            if ids & used_ids or games & used_games:
                raise ValueError('Games or IDs overlap between training, selection and assessment')
            used_ids |= ids
            used_games |= games
            for row in json.loads(manifest.read_text())['data']:
                if row != source_rows.get(row['id']):
                    raise ValueError('Fold row differs from official training source')
            if role == 'assessment':
                if ids & all_assessment:
                    raise ValueError('Duplicate outer assessment IDs')
                all_assessment |= ids
        if used_ids != source_rows.keys():
            raise ValueError('Fold does not partition the source')
    if all_assessment != source_rows.keys():
        raise ValueError('Outer assessment folds do not cover source exactly once')
    return protocol


def prepare_run(protocol_path: Path, fold_number: int, monitor: str, run: Path, smoke=False) -> dict:
    protocol = validate_protocol(protocol_path)
    if monitor not in protocol['variants']:
        raise ValueError('Unregistered variant')
    fold = protocol['folds'][fold_number]
    fold_root = Path(fold['splits']['train']['path']).parent.parent
    audit = prepare(fold_root, run, protocol['model_seed'], 'baseline', monitor)
    config_path = run / 'config.yaml'
    config = yaml.safe_load(config_path.read_text())
    common = config['DATA']['common']
    common['data_root'] = protocol['data_root']
    for split in ('train', 'valid'):
        common['splits'][split]['source_path'] = protocol['media_source']
    common['splits']['test'] = deepcopy(common['splits']['valid'])
    if smoke:
        config['TRAIN']['epochs'] = 1
        config['TRAIN']['sampling']['samples_per_class'] = 32
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    audit.update(phase='internal_cv_smoke' if smoke else 'internal_cv',
                 experiment=f'CV-{monitor}', fold=fold_number,
                 protocol_path=str(protocol_path.resolve()), protocol_sha256=sha256(protocol_path),
                 assessment=fold['splits']['assessment'],
                 official_validation_used=False, official_test_used=False,
                 config_sha256=sha256(config_path))
    (run / 'manifest-audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    create = sub.add_parser('create')
    create.add_argument('--source', type=Path, required=True)
    create.add_argument('--output', type=Path, required=True)
    run = sub.add_parser('run')
    run.add_argument('--protocol', type=Path, required=True)
    run.add_argument('--fold', type=int, choices=range(3), required=True)
    run.add_argument('--monitor', choices=['loss', 'balanced_accuracy'], required=True)
    run.add_argument('--run-dir', type=Path, required=True)
    run.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.command == 'create':
        report = create_protocol(args.source, args.output)
        print(json.dumps({f['fold']: {s: {'clips': r['count'], 'games': r['game_count'],
                    'high_pass': r['class_counts']['HIGH PASS']} for s, r in f['splits'].items()}
                          for f in report['folds']}, indent=2))
    else:
        report = prepare_run(args.protocol, args.fold, args.monitor, args.run_dir, args.smoke)
        print(json.dumps({'run': str(args.run_dir), 'fold': report['fold'], 'phase': report['phase']}))


if __name__ == '__main__':
    main()
