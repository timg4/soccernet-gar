import unittest
import numpy as np
from gar_models.fixed_pair import CLASSES,align,fuse,predictions

class FixedPairTests(unittest.TestCase):
    def test_semantic_alignment_and_float64_fixed_average(self):
        a=np.arange(1,11,dtype=np.float32)[None,:];a/=a.sum(1,keepdims=True)
        b=np.flip(a,1).copy();perm=[6,3,1,9,2,5,8,4,7,0];classes=[CLASSES[i] for i in perm]
        expected=(a.astype('float64')+b.astype('float64'))/2
        np.testing.assert_array_equal(fuse(a,CLASSES,b[:,perm],classes),expected)
        self.assertEqual(fuse(a,CLASSES,b[:,perm],classes).dtype,np.float64)
    def test_canonical_tie_and_average_before_argmax(self):
        a=np.zeros((1,10),np.float32);b=a.copy();a[0,0]=.6;a[0,3]=.4;b[0,1]=.6;b[0,3]=.4
        doc=predictions(['one'],fuse(a,CLASSES,b,CLASSES));self.assertEqual(doc['data'][0]['labels']['action']['label'],CLASSES[3])
        tie=np.full((1,10),.1,dtype=np.float64)
        self.assertEqual(predictions(['tie'],tie)['data'][0]['labels']['action']['label'],CLASSES[0])
    def test_bad_vectors_schema_duplicate_ids(self):
        p=np.full((1,10),.1,dtype=np.float32)
        with self.assertRaises(ValueError):align(p,[CLASSES[0]]*10)
        with self.assertRaises(ValueError):align(p*2,CLASSES)
        with self.assertRaises(ValueError):align(np.full((1,10),np.nan),CLASSES)
        with self.assertRaises(ValueError):fuse(p,CLASSES,np.repeat(p,2,0),CLASSES)
        with self.assertRaises(ValueError):predictions(['a','a'],np.repeat(p,2,0))
if __name__=='__main__':unittest.main()
