import unittest
import numpy as np
from gar_models.gin_mixture import predictions
from gar_models.fixed_ensemble import equal_mixture,canonical_probabilities


class GinMixtureTests(unittest.TestCase):
    def test_component_and_ensemble_ties_have_explicit_distinct_priorities(self):
        p=np.array([[.5,.5]])
        self.assertEqual(predictions(['x'],p,['A','B'],['B','A'])['data'][0]['labels']['action']['label'],'B')
        self.assertEqual(predictions(['x'],p,['A','B'])['data'][0]['labels']['action']['label'],'A')
        with self.assertRaises(ValueError):predictions(['x','x'],np.vstack([p,p]),['A','B'])

    def test_complete_vectors_float64_mixture_after_semantic_alignment(self):
        a=canonical_probabilities([[.45,.11,.44]],['PASS','SHOT','GOAL'],['GOAL','PASS','SHOT'])
        b=canonical_probabilities([[.45,.11,.44]],['SHOT','PASS','GOAL'],['GOAL','PASS','SHOT'])
        m=equal_mixture(a,b);self.assertEqual(m.dtype,np.float64)
        result=predictions(['x'],m,['GOAL','PASS','SHOT'])['data'][0]['labels']['action']
        self.assertEqual(result['label'],'GOAL');self.assertAlmostEqual(result['confidence'],.44)


if __name__=='__main__':unittest.main()
