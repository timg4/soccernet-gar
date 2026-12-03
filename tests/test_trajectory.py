"""Check invariants needed for a meaningful temporal-vs-pointwise comparison."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gar_models.trajectory import TrajectoryBranch,align_trajectory_features


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x = torch.randn(2, 16, 23, 8)
        self.mask = torch.ones(2, 16, 23, dtype=torch.bool)
        self.mask[:, :4, :5] = False

    def test_masked_values_and_all_missing_entities_do_not_change_output(self):
        for mode in ("pointwise", "temporal"):
            branch = TrajectoryBranch(mode)
            expected = branch(self.x, self.mask)
            changed = self.x.clone()
            changed[~self.mask] = float('nan')
            torch.testing.assert_close(branch(changed, self.mask), expected, rtol=0, atol=0)
            extended = torch.cat((self.x, torch.randn(2, 16, 2, 8)), dim=2)
            extended_mask = torch.cat((self.mask, torch.zeros(2, 16, 2, dtype=torch.bool)), dim=2)
            torch.testing.assert_close(branch(extended, extended_mask), expected)

    def test_consistent_player_permutation_preserves_embedding(self):
        permutation = torch.randperm(23)
        for mode in ("pointwise", "temporal"):
            branch = TrajectoryBranch(mode)
            torch.testing.assert_close(branch(self.x[:, :, permutation], self.mask[:, :, permutation]),
                                       branch(self.x, self.mask))

    def test_pointwise_control_cannot_exchange_information_between_frames(self):
        branch = TrajectoryBranch('pointwise')
        x = self.x.clone().requires_grad_()
        mask = torch.ones_like(self.mask)
        branch.encode(x, mask)[:, 7].sum().backward()
        self.assertEqual(x.grad[:, :7].abs().sum().item(), 0)
        self.assertEqual(x.grad[:, 8:].abs().sum().item(), 0)
        self.assertGreater(x.grad[:, 7].abs().sum().item(), 0)

    def test_temporal_branch_really_uses_adjacent_frames(self):
        branch = TrajectoryBranch('temporal')
        x = self.x.clone().requires_grad_()
        branch.encode(x, torch.ones_like(self.mask))[:, 7].sum().backward()
        self.assertGreater(x.grad[:, 6].abs().sum().item(), 0)
        self.assertEqual(x.grad[:, :5].abs().sum().item(), 0)
        self.assertEqual(x.grad[:, 10:].abs().sum().item(), 0)

    def test_padding_has_zero_input_gradient_and_empty_clip_is_finite(self):
        for mode in ("pointwise", "temporal"):
            branch = TrajectoryBranch(mode)
            x = self.x.clone().requires_grad_()
            branch(x, self.mask).square().sum().backward()
            self.assertEqual(x.grad[~self.mask].abs().sum().item(), 0)
            self.assertTrue(torch.isfinite(x.grad).all())
            empty = branch(self.x, torch.zeros_like(self.mask))
            self.assertTrue(torch.equal(empty, torch.zeros_like(empty)))

    def test_branch_parameter_counts_match_within_one_percent(self):
        counts = [sum(p.numel() for p in TrajectoryBranch(mode).parameters())
                  for mode in ("pointwise", "temporal")]
        self.assertLess(abs(counts[0]-counts[1])/max(counts), .01)

    def test_identity_routing_preserves_player_and_recomputes_delta(self):
        features=torch.zeros(2,23,8)
        features[:,:,5:7]=999  # deliberately wrong slot-based differences
        features[:,0,2]=1
        features[0,1:3,3]=1;features[1,1,3]=1
        features[0,1,0]=.1;features[0,2,0]=.2;features[1,1,0]=.3
        original=features.clone()
        routed=align_trajectory_features(features,torch.tensor([[0,1,2],[0,-1,1]]))
        torch.testing.assert_close(routed[:,2,0],torch.tensor([.2,.3]))
        self.assertAlmostEqual(routed[1,2,5].item(),.1*85/110,places=6)
        self.assertEqual(routed[1,1,2:5].abs().sum().item(),0)
        self.assertEqual(routed[0,:,5:7].abs().sum().item(),0)
        self.assertTrue(torch.equal(features,original))

    def test_empty_frames_at_clip_boundaries_do_not_change_branch(self):
        for mode in ('pointwise','temporal'):
            branch=TrajectoryBranch(mode)
            padded=torch.cat((torch.randn(2,3,23,8),self.x,torch.randn(2,2,23,8)),dim=1)
            mask=torch.cat((torch.zeros(2,3,23,dtype=torch.bool),self.mask,
                            torch.zeros(2,2,23,dtype=torch.bool)),dim=1)
            torch.testing.assert_close(branch(padded,mask),branch(self.x,self.mask))


if __name__ == '__main__':
    unittest.main()
