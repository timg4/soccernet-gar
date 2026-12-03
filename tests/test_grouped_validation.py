"""Leakage barriers for grouped selection and single-pass outer assessment."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from prepare_tracking_run import CLASSES, read_manifest, sha256
from prepare_grouped_validation import create_protocol, prepare_run, validate_protocol
from run_grouped_validation import validate_run
from summarize_grouped_validation import paired_game_bootstrap


class GroupedValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source/train/train.json'
        self.source.parent.mkdir(parents=True)
        rows = [{'id': f'{game}-{label}', 'metadata': {'game_id': str(game)},
                 'inputs': [{'type': 'tracking_parquet', 'path': f'train/{game}-{label}.parquet'}],
                 'labels': {'action': {'label': label}}}
                for game in range(15) for label in sorted(CLASSES)]
        self.document = {'hf_split': 'train', 'data': rows}
        self.source.write_text(json.dumps(self.document))
        self.output = self.root / 'protocol'
        self.protocol = create_protocol(self.source, self.output)
        self.path = self.output / 'protocol.json'

    def test_every_source_game_assessed_once_and_never_shared_with_inner_data(self):
        assessment_games = []
        for fold in self.protocol['folds']:
            groups = [set(fold['splits'][role]['game_ids']) for role in ('train', 'valid', 'assessment')]
            self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
            assessment_games.extend(groups[2])
        self.assertEqual(len(assessment_games), 15)
        self.assertEqual(len(set(assessment_games)), 15)
        other = self.root / 'repeat'
        repeated = create_protocol(self.source, other)
        for a, b in zip(self.protocol['folds'], repeated['folds']):
            for role in a['splits']:
                self.assertEqual(a['splits'][role]['game_ids'], b['splits'][role]['game_ids'])

    def test_official_validation_or_test_cannot_define_protocol(self):
        for split in ('valid', 'test'):
            self.document['hf_split'] = split
            self.source.write_text(json.dumps(self.document))
            with self.assertRaisesRegex(ValueError, 'official training'):
                create_protocol(self.source, self.root / split)

    def test_overlap_rejected_even_if_manifest_hashes_are_updated(self):
        fold = self.protocol['folds'][0]
        train = Path(fold['splits']['train']['path'])
        valid = Path(fold['splits']['valid']['path'])
        valid.write_text(train.read_text())
        _, fold['splits']['valid'] = read_manifest(valid)
        self.path.write_text(json.dumps(self.protocol))
        with self.assertRaisesRegex(ValueError, 'overlap'):
            validate_protocol(self.path)

    def test_source_or_fold_tampering_fails_closed(self):
        self.source.write_text(self.source.read_text() + ' ')
        with self.assertRaisesRegex(ValueError, 'Source manifest changed'):
            validate_protocol(self.path)

    def test_only_selection_differs_and_outer_manifest_is_absent_from_training_config(self):
        configs = []
        for monitor in ('loss', 'balanced_accuracy'):
            run = self.root / monitor
            audit = prepare_run(self.path, 0, monitor, run)
            self.assertEqual(validate_run(run), audit)
            config = yaml.safe_load((run / 'config.yaml').read_text())
            common = config['DATA']['common']
            self.assertEqual(common['splits']['test'], common['splits']['valid'])
            self.assertNotIn(audit['assessment']['path'], (run / 'config.yaml').read_text())
            self.assertEqual(config['TRAIN']['epochs'], 100)
            self.assertEqual(config['TRAIN']['sampling']['samples_per_class'], 4000)
            configs.append(deepcopy(config['TRAIN']))
        configs[1]['selection'] = configs[0]['selection']
        self.assertEqual(*configs)

    def test_outer_in_training_time_alias_rejected_even_with_updated_config_hash(self):
        run = self.root / 'run'
        audit = prepare_run(self.path, 0, 'balanced_accuracy', run)
        path = run / 'config.yaml'
        config = yaml.safe_load(path.read_text())
        config['DATA']['common']['splits']['test']['annotation_path'] = audit['assessment']['path']
        path.write_text(yaml.safe_dump(config))
        audit['config_sha256'] = sha256(path)
        (run / 'manifest-audit.json').write_text(json.dumps(audit))
        with self.assertRaisesRegex(ValueError, 'alias'):
            validate_run(run)

    def test_bootstrap_resamples_entire_games_and_preserves_pairing(self):
        labels = sorted(CLASSES)
        truth = {'data': [{'id': f'{g}-{i}', 'metadata': {'game_id': str(g)},
                           'labels': {'action': {'label': label}}}
                          for g in range(2) for i, label in enumerate(labels)]}
        first, second = deepcopy(truth), deepcopy(truth)
        for i, row in enumerate(first['data']):
            row['labels']['action']['label'] = labels[(i+1) % 10]
        for i, row in enumerate(second['data'][10:]):
            row['labels']['action']['label'] = labels[(i+1) % 10]
        report = paired_game_bootstrap(truth, first, second, repeats=2000)
        self.assertEqual(report['gain_pp_percentile_95_interval'], [0., 100.])
        identical = paired_game_bootstrap(truth, second, second, repeats=200)
        self.assertEqual(identical['gain_pp_percentile_95_interval'], [0., 0.])

    def test_bootstrap_does_not_silently_drop_missing_classes(self):
        truth = {'data': [{'id': str(i), 'metadata': {'game_id': str(i)},
                           'labels': {'action': {'label': label}}}
                          for i, label in enumerate(sorted(CLASSES))]}
        report = paired_game_bootstrap(truth, truth, truth, repeats=200)
        self.assertGreater(report['incomplete_class_fraction'], .01)
        self.assertIsNone(report['gain_pp_percentile_95_interval'])

    def test_bootstrap_rejects_incomplete_prediction_sets(self):
        truth = {'data': self.document['data']}
        missing = deepcopy(truth)
        missing['data'].pop()
        with self.assertRaisesRegex(ValueError, 'same examples'):
            paired_game_bootstrap(truth, truth, missing)


if __name__ == '__main__':
    unittest.main()
