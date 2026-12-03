"""Mechanism checks for the untrained relation prototype, not score tests."""
import unittest

import torch

from gar_models.relations import RelationBranch, pair_geometry


class RelationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x = torch.zeros(1, 16, 4, 8)
        self.x[:, :, 0, 2] = 1
        self.x[:, :, 1:3, 3] = 1
        self.x[:, :, 3, 4] = 1
        self.x[..., :2] = torch.randn(1, 16, 4, 2) / 10
        self.mask = torch.ones(1, 16, 4, dtype=torch.bool)

    def test_pairs_include_all_opponents_and_ball_players_without_distance_cutoff(self):
        _, mask = pair_geometry(self.x, self.mask)
        expected = {(0, 1), (0, 2), (0, 3), (1, 3), (2, 3), (3, 1), (3, 2)}
        actual = {divmod(i, 4) for i in mask[0, 0].nonzero().flatten().tolist()}
        self.assertEqual(actual, expected)

    def test_high_ball_and_small_horizontal_distance_remain_distinct(self):
        self.x[..., :2] = 0
        self.x[:, :, 0, 7] = 9 / 30
        geometry, mask = pair_geometry(self.x, self.mask)
        self.assertTrue(mask[0, 0, 1])
        self.assertEqual(geometry[0, 0, 1, 18].item(), 0)
        self.assertAlmostEqual(geometry[0, 0, 1, 7].item(), .3, places=6)

    def test_missing_ball_does_not_remove_available_opponent_pairs(self):
        self.mask[:, :, 0] = False
        self.x[:, :, 0] = float('nan')
        geometry, mask = pair_geometry(self.x, self.mask)
        self.assertTrue(torch.isfinite(geometry).all())
        self.assertFalse(mask.reshape(1, 16, 4, 4)[:, :, 0].any())
        self.assertTrue(mask.reshape(1, 16, 4, 4)[:, :, 1, 3].all())

    def test_displacements_are_identity_aligned_and_do_not_cross_missing_frames(self):
        self.x[:, :, 1, 0] = torch.arange(16) / 85
        self.x[..., 5:7] = 999  # Deliberately invalid slot differences must be replaced.
        self.mask[:, 7, 1] = False
        geometry, _ = pair_geometry(self.x, self.mask)
        self.assertAlmostEqual(geometry[0, 6, 1, 13].item(), 1 / 110, places=6)
        self.assertEqual(geometry[0, 8, 1, 13].item(), 0)
        self.assertEqual(geometry[0, 8, 1, 22].item(), 0)
        self.assertEqual(geometry[0, 0, 1, 22].item(), 0)

    def test_entity_reordering_padding_and_masked_nan_do_not_change_output(self):
        order = torch.tensor([3, 0, 2, 1])
        for mode in ('pointwise', 'temporal'):
            branch = RelationBranch(mode)
            expected = branch(self.x, self.mask)
            torch.testing.assert_close(branch(self.x[:, :, order], self.mask[:, :, order]), expected)
            x = torch.cat((self.x, torch.full((1, 16, 2, 8), float('nan'))), 2)
            mask = torch.cat((self.mask, torch.zeros(1, 16, 2, dtype=torch.bool)), 2)
            torch.testing.assert_close(branch(x, mask), expected)
            empty = branch(self.x, torch.zeros_like(self.mask))
            self.assertTrue(torch.equal(empty, torch.zeros_like(empty)))

    def test_only_temporal_variant_exchanges_information_between_frames(self):
        geometry, mask = pair_geometry(self.x, self.mask)
        for mode in ('pointwise', 'temporal'):
            branch = RelationBranch(mode)
            x = geometry.detach().clone().requires_grad_()
            branch.encode_pairs(x, mask)[:, 7].square().sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            neighbor_gradient = x.grad[:, 6].abs().sum().item()
            if mode == 'pointwise':
                self.assertEqual(neighbor_gradient, 0)
            else:
                self.assertGreater(neighbor_gradient, 0)
            self.assertEqual(x.grad[:, :5].abs().sum().item(), 0)
            self.assertEqual(x.grad[~mask].abs().sum().item(), 0)

    def test_parameter_budget_and_shared_initialization(self):
        models = []
        for mode in ('pointwise', 'temporal'):
            torch.manual_seed(42)
            models.append(RelationBranch(mode))
        counts = [sum(p.numel() for p in m.parameters()) for m in models]
        self.assertEqual(counts, [10143, 10144])
        for name, value in models[0].state_dict().items():
            if name.startswith(('pair_encoder.', 'projection.')):
                self.assertTrue(torch.equal(value, models[1].state_dict()[name]))


if __name__ == '__main__':
    unittest.main()
