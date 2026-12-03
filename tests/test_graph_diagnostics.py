import unittest
import numpy as np
from gar_models.graph_diagnostics import representation_stats


class RepresentationTests(unittest.TestCase):
    def test_collapsed_vectors(self):
        r=representation_stats(np.tile([1.,2.,3.],(5,1)))
        self.assertAlmostEqual(r['mean_pair_cosine'],1);self.assertEqual(r['centered_variance_fraction'],0)
        self.assertAlmostEqual(r['participation_rank'],1);self.assertEqual(r['centered_participation_rank'],0)

    def test_orthogonal_vectors(self):
        r=representation_stats(np.eye(4));self.assertAlmostEqual(r['mean_pair_cosine'],0)
        self.assertAlmostEqual(r['participation_rank'],4);self.assertAlmostEqual(r['centered_participation_rank'],3)

    def test_rotation_and_scaling(self):
        x=np.random.default_rng(7).normal(size=(8,6));q=np.linalg.qr(np.random.default_rng(9).normal(size=(6,6)))[0]
        a,b=representation_stats(x),representation_stats(3*x@q)
        for k in ['mean_pair_cosine','centered_variance_fraction','participation_rank','centered_participation_rank']:
            self.assertAlmostEqual(a[k],b[k],places=12)

    def test_zero_and_empty(self):
        self.assertIsNone(representation_stats(np.zeros((1,4))))
        r=representation_stats(np.zeros((4,4)));self.assertIsNone(r['mean_pair_cosine']);self.assertIsNone(r['centered_variance_fraction'])


if __name__=='__main__':unittest.main()
