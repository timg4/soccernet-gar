"""No test-label decoding, accidental scoring targets or malformed uploads."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from stage_submission_tracking import blind_records, COLUMNS
from infer_submission_e01 import package, blind_collate
from gar_models.submission_io import read_tracking_columns, TRACKING_COLUMNS


class SubmissionTests(unittest.TestCase):
    def test_tracking_reader_explicitly_excludes_event_annotation_columns(self):
        sentinel = object()
        with patch('pandas.read_parquet', return_value=sentinel) as reader:
            self.assertIs(read_tracking_columns('example.parquet'), sentinel)
        reader.assert_called_once_with('example.parquet', columns=TRACKING_COLUMNS)
        self.assertEqual(set(TRACKING_COLUMNS), {'videoTimeMs', 'frameNum', 'period', 'balls', 'homePlayers', 'awayPlayers'})
        self.assertTrue({'game_event_type', 'possession_event_type', 'game_event_id', 'player_id', 'team_id'}.isdisjoint(TRACKING_COLUMNS))

    def fixture(self):
        return {'version': '2.0', 'task': 'action_classification', 'data': [
            {'id': 'test_000000', 'labels': {'action': {'label': 'PASS', 'confidence': .75}}},
            {'id': 'test_000001', 'labels': {'action': {'label': 'HIGH PASS', 'confidence': .25}}}]}

    def test_blind_routing_never_accesses_annotation_payload_or_header(self):
        class RestrictedRow(dict):
            def __getitem__(self, key):
                if key not in COLUMNS:
                    raise AssertionError('Annotation payload accessed')
                return super().__getitem__(key)
        rows = [RestrictedRow(sample_id=f'test_{i:06d}', sample_index=i,
            shard_name='shard-000000.tar', sample_payload='must not decode', header='must not decode') for i in range(2)]
        result = blind_records(rows, 2)
        self.assertEqual([r['id'] for r in result], ['test_000000', 'test_000001'])
        self.assertTrue(all(set(r) == {'id', 'index', 'shard', 'input'} for r in result))

    def test_blind_routing_rejects_duplicates_unsafe_paths_and_missing_samples(self):
        good = {'sample_id': 'test_000000', 'sample_index': 0, 'shard_name': 'shard-000000.tar'}
        for rows, count in [([good, good], 2), ([dict(good, shard_name='../bad.tar')], 1), ([good], 2)]:
            with self.assertRaises(ValueError):
                blind_records(rows, count)

    def test_archive_has_exactly_one_root_prediction_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'submission.zip'
            document = self.fixture()
            report = package(document, ['test_000000', 'test_000001'], path, expected_count=2)
            self.assertEqual(report['samples'], 2)
            with zipfile.ZipFile(path) as archive:
                self.assertEqual(archive.namelist(), ['predictions.json'])
                self.assertEqual(json.loads(archive.read('predictions.json')), document)

    def test_missing_or_duplicate_predictions_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            for document in [dict(self.fixture(), data=self.fixture()['data'][:1]),
                             dict(self.fixture(), data=[self.fixture()['data'][0]]*2)]:
                with self.assertRaises(ValueError):
                    package(document, ['test_000000', 'test_000001'], Path(folder)/'bad.zip', expected_count=2)

    def test_unknown_classes_and_nan_confidence_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            for alteration in [{'label': 'UNKNOWN'}, {'confidence': float('nan')}]:
                document = deepcopy(self.fixture())
                document['data'][0]['labels']['action'].update(alteration)
                with self.assertRaises(ValueError):
                    package(document, ['test_000000', 'test_000001'], Path(folder)/'bad.zip', expected_count=2)

    def test_extra_input_or_annotation_fields_cannot_enter_submission(self):
        with tempfile.TemporaryDirectory() as folder:
            for target, key in [('row', 'inputs'), ('action', 'ground_truth'), ('root', 'labels')]:
                document = deepcopy(self.fixture())
                container = document if target == 'root' else document['data'][0] if target == 'row' else document['data'][0]['labels']['action']
                container[key] = 'forbidden'
                with self.assertRaises(ValueError):
                    package(document, ['test_000000', 'test_000001'], Path(folder)/'bad.zip', expected_count=2)

    def test_inference_collator_refuses_labeled_items(self):
        with self.assertRaisesRegex(ValueError, 'genuinely unlabeled'):
            blind_collate([{'label': 0}])
        with self.assertRaisesRegex(ValueError, 'genuinely unlabeled'):
            blind_collate([{'labels': None}])


if __name__ == '__main__':
    unittest.main()
