"""Check native ties and loss/rescue accounting used by descriptive D09."""
import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from diagnose_sum_mean_errors import CLASSES,native_decisions,decompose,metrics

class ErrorDecompositionTests(unittest.TestCase):
    def test_native_tie_priority(self):
        v=np.full((1,10),.01);v[0,0]=v[0,1]=.46
        native=[CLASSES[1],CLASSES[0]]+CLASSES[2:]
        self.assertEqual(native_decisions(v,CLASSES,native).tolist(),[1])
        self.assertEqual(v.argmax(1).tolist(),[0])

    def test_four_cohorts_include_both_wrong_recovery_and_tie_loss(self):
        y=np.array([0,0,0,0,0,0]);p=dict(SUM=np.array([0,0,1,1,0,1]),MEAN=np.array([0,1,0,2,0,0]),mixture=np.array([0,1,0,0,1,1]))
        r=decompose(y,p)[0]
        self.assertEqual(r['lost_from_SUM'],2);self.assertEqual(r['rescued_from_SUM'],2);self.assertEqual(r['net_correct'],0)
        self.assertEqual(r['cohorts']['both_wrong']['mixture_correct'],1)
        self.assertEqual(r['cohorts']['both_correct']['samples'],2)
        self.assertEqual(r['cohorts']['both_correct']['mixture_correct'],1)

    def test_class_attribution_sums_to_ten_class_BA_difference(self):
        y=np.array(list(range(10))+[0]*90);s=y.copy();s[-10:]=1;m=s.copy();m[0]=1;m[1]=0;m[-10:]=0
        p=dict(SUM=s,MEAN=m,mixture=m);r=decompose(y,p)
        actual=100*(metrics(y,m)['balanced_accuracy']-metrics(y,s)['balanced_accuracy'])
        self.assertAlmostEqual(sum(x['overall_BA_change_pp'] for x in r),actual,places=12)
        self.assertNotEqual(metrics(y,m)['balanced_accuracy'],metrics(y,m)['accuracy'])

if __name__=='__main__':unittest.main()
