"""G09 prototype checks: geometry, missingness, time and original GNN identity."""
import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'runs/graph-diagnosis-20261030/dependencies'))
import torch
from gar_models.duel_readout import DuelResidual, DuelTracking, local_duel_context


def inputs():
    x = torch.full((1, 16, 23, 8), -2., dtype=torch.float64)
    x[..., :5, :] = 0
    x[..., 0, 2] = 1
    x[..., 1:3, 3] = 1
    x[..., 3:5, 4] = 1
    x[..., 1, 0] = 1 / 85
    x[..., 2, 0] = 3 / 85
    x[..., 3, 1] = 2 / 50
    x[..., 4, 1] = 4 / 50
    x[..., 0, 7] = 2 / 30
    h = torch.arange(16 * 23 * 64, dtype=torch.float64).reshape(1, 16, 23, 64) / 1000
    return x, h


class DuelContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_metric_expectations_and_team_exchange(self):
        x, h = inputs()
        context, valid = local_duel_context(x, h)
        self.assertTrue(valid.all())
        wh = torch.tensor([.5, .1], dtype=x.dtype); wh /= wh.sum()
        wa = torch.tensor([1 / 5, 1 / 17], dtype=x.dtype); wa /= wa.sum()
        expected_h = (h[0, 0, 1:3] * wh[:, None]).sum(0)
        expected_a = (h[0, 0, 3:5] * wa[:, None]).sum(0)
        torch.testing.assert_close(context[0, 0, 0, 64:128], expected_h)
        torch.testing.assert_close(context[0, 0, 0, 128:192], expected_a)
        dh = (wh * torch.tensor([1., 3.])).sum() / 100
        da = (wa * torch.tensor([2., 4.])).sum() / 100
        gap = sum(wh[i] * wa[j] * (a * a + b * b)**.5
                  for i, a in enumerate([1., 3.]) for j, b in enumerate([2., 4.])) / 100
        torch.testing.assert_close(context[0, 0, 0, -4:], torch.stack([dh, da, gap, x[0, 0, 0, 7]]))
        swapped = x.clone(); swapped[..., 3:5] = x[..., [4, 3]]
        alternative, _ = local_duel_context(swapped, h)
        torch.testing.assert_close(alternative, context[:, [1, 0]], rtol=0, atol=0)

    def test_per_frame_permutation_missing_and_height(self):
        x, h = inputs(); expected, _ = local_duel_context(x, h)
        xp, hp = x.clone(), h.clone()
        for t in range(16):
            order = torch.randperm(23)
            xp[:, t] = x[:, t, order]; hp[:, t] = h[:, t, order]
        actual, _ = local_duel_context(xp, hp)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        h[..., 5:, :] = 1e20
        torch.testing.assert_close(local_duel_context(x, h)[0], expected, rtol=0, atol=0)
        high = x.clone(); high[..., 0, 7] = 10 / 30
        changed, _ = local_duel_context(high, h)
        torch.testing.assert_close(changed[..., :-1], expected[..., :-1], rtol=0, atol=0)
        self.assertTrue((changed[..., -1] > expected[..., -1]).all())
        for slot in [0, slice(1, 3), slice(3, 5)]:
            missing = x.clone(); missing[..., slot, :] = -2
            context, valid = local_duel_context(missing, h)
            self.assertFalse(valid.any()); self.assertEqual(context.abs().sum(), 0)

    def test_time_support_masks_and_team_symmetry(self):
        x, h = inputs(); residual = DuelResidual().double()
        with torch.no_grad():
            for p in residual.parameters(): p.fill_(.05)
        h.requires_grad_(); residual(x, h)[:, 8].sum().backward()
        self.assertGreater(h.grad[:, 7].abs().sum(), 0)
        self.assertGreater(h.grad[:, 9].abs().sum(), 0)
        self.assertEqual(h.grad[:, :7].abs().sum(), 0)
        self.assertEqual(h.grad[:, 10:].abs().sum(), 0)
        self.assertEqual(h.grad[..., 5:, :].abs().sum(), 0)
        swapped = x.clone(); swapped[..., 3:5] = x[..., [4, 3]]
        torch.testing.assert_close(residual(swapped, h), residual(x, h), rtol=1e-12, atol=1e-12)
        missing = x.clone(); missing[:, 8] = -2
        self.assertEqual(residual(missing, h)[:, 8].abs().sum(), 0)
        with self.assertRaises(ValueError):
            bad = x.clone(); bad[..., 1, 2:5] = torch.tensor([1., 0., 0.])
            local_duel_context(bad, h)


class OriginalGNNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from diagnose_known_graph_layers import exact_classes, assemble
        torch.set_num_threads(1)
        scope, tracking, _ = exact_classes()
        state = torch.load(ROOT / 'runs/g07-results-20261102/s42-f0-control/checkpoint.pt', map_location='cpu', weights_only=True)
        cls.base = assemble(scope, state)
        import json
        import numpy as np
        raw = json.loads((ROOT / 'runs/d09-inspection-20261109/native-rows.json').read_text())
        rows = next(c for c in raw['clips'] if c['id'] == 'train_016749')['source_rows']
        parsed = [tracking.parse_frame(row) for row in rows]
        features = tracking.normalize_features(tracking.compute_deltas(np.stack([v[0] for v in parsed])))
        # Explicit self-edges suffice to verify forward/gradient composition;
        # real native role graphs and augmentation are a separate start gate.
        cls.batch = dict(x=torch.tensor(features).reshape(368, 8),
                         edge_index=torch.stack([torch.arange(368), torch.arange(368)]),
                         batch=torch.arange(16).repeat_interleave(23), batch_size=1, seq_len=16)

    def test_initial_logits_rng_common_gradients_and_reload(self):
        base = copy.deepcopy(self.base).requires_grad_(True)
        rng = torch.get_rng_state().clone()
        candidate = DuelTracking(copy.deepcopy(base))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(sum(p.numel() for p in candidate.parameters()), 182782)
        self.assertEqual(sum(p.numel() for p in candidate.duel.parameters()), 2272)
        for training in [False, True]:
            base.train(training); candidate.train(training)
            torch.manual_seed(123); expected = base(self.batch)
            torch.manual_seed(123); actual = candidate(self.batch)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        base.eval(); candidate.eval(); base.zero_grad(); candidate.zero_grad()
        base(self.batch).square().sum().backward()
        candidate(self.batch).square().sum().backward()
        for (name, p), (other, q) in zip(base.named_parameters(), candidate.base.named_parameters(), strict=True):
            self.assertEqual(name, other)
            torch.testing.assert_close(q.grad, p.grad, rtol=0, atol=0)
        self.assertGreater(candidate.duel.project.weight.grad.abs().sum(), 0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in candidate.parameters()))
        loaded = DuelTracking(copy.deepcopy(self.base))
        loaded.load_state_dict(candidate.state_dict(), strict=True); loaded.eval()
        torch.testing.assert_close(loaded(self.batch), candidate(self.batch), rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
