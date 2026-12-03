"""Reject broken R01 gates before training or partial-score calculation."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import importlib.util
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_relation_run import read_plan, smoke_rows, validate_smoke, validate_routing_source
from prepare_tracking_run import CLASSES, sha256
from summarize_relations import summarize_full
from gar_models.relation_data import RelationDataset


class ProtocolTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('opensportslib'), 'Requires pinned native OpenSportsLib')
    def test_loader_accepts_reference_normalized_namespace_splits(self):
        from run_relations import make_loader
        class Reference:
            def __len__(self): return 3
        config = SimpleNamespace(DATA=SimpleNamespace(common=SimpleNamespace(splits=SimpleNamespace(
            valid=SimpleNamespace(dataloader=SimpleNamespace(batch_size=32, num_workers=0))))))
        loader = make_loader(Reference(), config, 'valid', {}, torch.Generator().manual_seed(42))
        self.assertEqual(loader.batch_size, 32)
        self.assertEqual(loader.num_workers, 0)
        self.assertFalse(loader.drop_last)

    def test_routing_accepts_same_resolved_path_but_rejects_changed_content(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = {'path': str(root / 'train.json'), 'sha256': 'same-content', 'count': 62159}
            routing = {'complete': True, 'source': dict(source, path=str(root / 'sub' / '..' / 'train.json'))}
            validate_routing_source(routing, source)
            routing['source']['sha256'] = 'changed-content'
            with self.assertRaisesRegex(ValueError, 'Routing source mismatch'):
                validate_routing_source(routing, source)

    def test_functional_subset_is_deterministic_and_contains_all_ten_classes(self):
        rows = [{'id': f'{c}-{i}', 'labels': {'action': {'label': c}}} for c in sorted(CLASSES) for i in range(12)]
        selected = smoke_rows({'data': rows})
        self.assertEqual(selected, smoke_rows({'data': list(reversed(rows))}))
        self.assertEqual(len(selected), 80)
        self.assertEqual({r['labels']['action']['label'] for r in selected}, CLASSES)

    def test_changed_implementation_blocks_plan_before_reading_training_data(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'plan.json'
            path.write_text(json.dumps({'experiment': 'R01', 'variants': ['pointwise', 'temporal'],
                'model_seed': 42, 'implementation_sha256': {'gar_models/relations.py': 'changed'}}))
            with self.assertRaisesRegex(ValueError, 'Frozen implementation'):
                read_plan(path)

    def smoke_fixture(self, root):
        plan = root / 'plan.json'
        plan.write_text(json.dumps({'parameters': {'pointwise': 194749, 'temporal': 194750}}))
        checks = []
        for i, variant in enumerate(['pointwise', 'temporal']):
            result, checkpoint = root / (variant + '.json'), root / (variant + '.pt')
            result.write_text('{}')
            checkpoint.write_bytes(b'technical fixture only')
            checks.append({'variant': variant, 'parameters': 194749+i,
                'label_mismatches': 0, 'max_confidence_difference': 0,
                'result_path': str(result), 'result_sha256': sha256(result),
                'checkpoint_path': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint)})
        proof = {'passed': True, 'plan_sha256': sha256(plan), 'common_initialization_equal': True, 'checks': checks}
        return plan, proof

    def test_missing_variant_or_failed_replay_blocks_full_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan, proof = self.smoke_fixture(root)
            path = root / 'proof.json'
            path.write_text(json.dumps(proof))
            validate_smoke(path, plan)
            for altered in [dict(proof, checks=proof['checks'][:1]), deepcopy(proof)]:
                if len(altered['checks']) == 2:
                    altered['checks'][1]['label_mismatches'] = 1
                path.write_text(json.dumps(altered))
                with self.assertRaises(ValueError):
                    validate_smoke(path, plan)

    def test_changed_smoke_checkpoint_blocks_full_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plan, proof = self.smoke_fixture(root)
            path = root / 'proof.json'
            path.write_text(json.dumps(proof))
            Path(proof['checks'][0]['checkpoint_path']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'artifact changed'):
                validate_smoke(path, plan)

    def test_partial_results_cannot_produce_a_score(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ledger = root / 'ledger.txt'
            ledger.write_text('\n'.join(str(root / f'run-{i}') for i in range(6)))
            with self.assertRaisesRegex(ValueError, 'All six complete'):
                summarize_full(root / 'no-plan-loaded.json', ledger, root / 'summary.json')
            self.assertFalse((root / 'summary.json').exists())

    def test_reference_sampling_is_delegated_without_using_routing_as_features(self):
        class Reference:
            label_map = {0: 'PASS'}
            def num_classes(self): return 10
            def get_sample_weights(self): return [1., 2.]
            def get_class_weights(self, **kwargs): return kwargs
        dataset = RelationDataset(Reference(), {'routing-only': {'indices': [[0]]}})
        self.assertEqual(dataset.num_classes(), 10)
        self.assertEqual(dataset.get_sample_weights(), [1., 2.])
        self.assertEqual(dataset.get_class_weights(sqrt=True), {'sqrt': True})
        self.assertEqual(dataset.label_map, {0: 'PASS'})


if __name__ == '__main__':
    unittest.main()
