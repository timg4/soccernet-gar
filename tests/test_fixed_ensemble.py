import unittest
import numpy as np
from gar_models.fixed_ensemble import canonical_probabilities, equal_mixture


class FixedEnsembleTests(unittest.TestCase):
    def test_class_order_is_semantic(self):
        first = canonical_probabilities([[.7, .2, .1]], ['PASS', 'SHOT', 'GOAL'], ['GOAL', 'PASS', 'SHOT'])
        second = canonical_probabilities([[.3, .6, .1]], ['SHOT', 'PASS', 'GOAL'], ['GOAL', 'PASS', 'SHOT'])
        np.testing.assert_allclose(equal_mixture(first, second), [[.1, .65, .25]])

    def test_full_vectors_not_winner_votes(self):
        # Two winners disagree; the third class wins their full-vector mean.
        a = np.array([[.45, .11, .44]])
        b = np.array([[.11, .45, .44]])
        self.assertEqual(equal_mixture(a, b).argmax(1).tolist(), [2])

    def test_reject_bad_class_maps(self):
        for classes in [['A', 'A'], ['A', 'C']]:
            with self.assertRaises(ValueError):
                canonical_probabilities([[.5, .5]], classes, ['A', 'B'])

    def test_reject_nonprobabilities(self):
        for p in [[[float('nan'), .5]], [[-.1, 1.1]], [[.2, .2]], [[1, 0, 0]]]:
            with self.assertRaises(ValueError):
                canonical_probabilities(p, ['A', 'B'], ['A', 'B'])

    def test_fixed_ties_follow_canonical_order(self):
        a = canonical_probabilities([[.8, .2]], ['B', 'A'], ['A', 'B'])
        b = canonical_probabilities([[.8, .2]], ['A', 'B'], ['A', 'B'])
        self.assertEqual(equal_mixture(a, b).argmax(1).tolist(), [0])


if __name__ == '__main__':
    unittest.main()
