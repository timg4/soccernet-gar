import copy
from pathlib import Path
import sys
import unittest

PRIVATE = Path(__file__).resolve().parents[1] / 'runs/graph-diagnosis-20261030/dependencies'
if PRIVATE.exists():
    sys.path.insert(0, str(PRIVATE))
import torch
from torch import nn
from torch_geometric.nn import GINConv
from gar_models.aggregation import configure_aggregation
from gar_models.aggregation_protocol import bootstrap_counts


def fixture():
    model = nn.Module(); model.backbone = nn.Module()
    model.backbone.gcn_layers = nn.ModuleList()
    for _ in range(20):
        layer = nn.Module(); layer.conv = GINConv(nn.Identity(), eps=.5, train_eps=True)
        model.backbone.gcn_layers.append(layer)
    return model


class AggregationTests(unittest.TestCase):
    def test_unequal_degrees_isolation_and_self_message(self):
        model = configure_aggregation(fixture(), 'mean'); conv = model.backbone.gcn_layers[0].conv.double()
        x = torch.tensor([[2., 4.], [6., 8.], [10., 12.], [14., 16.]], dtype=torch.float64)
        # Node 0 receives 1 and 2; node 1 receives 0; nodes 2/3 are isolated.
        edges = torch.tensor([[1, 2, 0], [0, 0, 1]])
        expected = torch.stack([1.5*x[0] + (x[1]+x[2])/2, 1.5*x[1]+x[0], 1.5*x[2], 1.5*x[3]])
        torch.testing.assert_close(conv(x, edges), expected, rtol=0, atol=0)
        # No neighbors means zero neighbor message, including the full-empty case.
        torch.testing.assert_close(conv(x, edges[:, :0]), 1.5*x, rtol=0, atol=0)

    def test_gradients_match_independent_neighbor_mean(self):
        conv = configure_aggregation(fixture(), 'mean').backbone.gcn_layers[0].conv.double()
        x = torch.tensor([[2.], [7.], [13.]], dtype=torch.float64, requires_grad=True)
        edges = torch.tensor([[1, 2, 0], [0, 0, 1]])
        actual = conv(x, edges).square().sum()
        expected = torch.stack([1.5*x[0]+(x[1]+x[2])/2, 1.5*x[1]+x[0], 1.5*x[2]]).square().sum()
        gx, ge = torch.autograd.grad(actual, (x, conv.eps), retain_graph=True)
        ex = torch.autograd.grad(expected, x)[0]
        torch.testing.assert_close(gx, ex, rtol=0, atol=0)
        torch.testing.assert_close(ge, (2*conv(x, edges)*x).sum().reshape_as(ge), rtol=0, atol=0)

    def test_sum_control_state_rng_and_reload(self):
        base = fixture(); old = copy.deepcopy(base)
        rng = torch.get_rng_state().clone()
        configure_aggregation(base, 'mean')
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(set(base.state_dict()), set(old.state_dict()))
        for name, value in base.state_dict().items():
            self.assertTrue(torch.equal(value, old.state_dict()[name]))
        configure_aggregation(base, 'sum')
        x = torch.tensor([[2.], [3.], [5.]])
        edges = torch.tensor([[1, 2], [0, 0]])
        self.assertTrue(torch.equal(base.backbone.gcn_layers[0].conv(x, edges), old.backbone.gcn_layers[0].conv(x, edges)))
        restored = configure_aggregation(fixture(), 'mean'); restored.load_state_dict(old.state_dict(), strict=True)
        self.assertEqual(restored.backbone.gcn_layers[0].conv.aggr, 'mean')

    def test_sparse_and_dense_dispatch_agree(self):
        conv = configure_aggregation(fixture(), 'mean').backbone.gcn_layers[0].conv.double()
        x = torch.tensor([[2.], [3.], [7.]], dtype=torch.float64)
        edges = torch.tensor([[1, 2, 0], [0, 0, 1]])
        adj_t = torch.sparse_coo_tensor(edges.flip(0), torch.ones(3, dtype=x.dtype), (3, 3)).coalesce().to_sparse_csr()
        torch.testing.assert_close(conv(x, edges), conv(x, adj_t), rtol=0, atol=0)

    def test_class_balanced_bootstrap_and_fixed_contrasts(self):
        # Identical per-game class recalls; 90% vs 100% BA despite a dominant class.
        support = torch.ones((3, 10), dtype=torch.int64).numpy() * 10; support[:, 0] = 1000
        counts = torch.tensor(support).repeat(4, 1, 1).numpy()
        counts[0, :, 9] = 0; counts[1, :, 8:] = 0
        result = bootstrap_counts(support, counts, repeats=300, seed=12)
        self.assertEqual(result['incomplete_class_repeats'], 0)
        self.assertEqual(result['comparisons']['original_mean_vs_original_sum']['interval_97_5'], [10., 10.])
        self.assertEqual(result['comparisons']['completed_mean_vs_completed_sum']['interval_95'], [20., 20.])
        self.assertEqual(result['comparisons']['interaction']['interval_95'], [10., 10.])

    def test_missing_class_resamples_are_not_silently_dropped(self):
        support = torch.zeros((2, 10), dtype=torch.int64).numpy(); support[0, :5] = 1; support[1, 5:] = 1
        result = bootstrap_counts(support, torch.tensor(support).repeat(4, 1, 1).numpy(), repeats=1000)
        self.assertGreater(result['incomplete_class_fraction'], .01)
        self.assertIsNone(result['comparisons']['original_mean_vs_original_sum']['interval_97_5'])


if __name__ == '__main__':
    unittest.main()
