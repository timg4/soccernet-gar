import sys,unittest
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gar_models.temporal_diagnostics import pooling_trace

class TemporalDiagnosticTests(unittest.TestCase):
    def head(self):
        h=torch.nn.Linear(3,2,bias=False).eval()
        with torch.no_grad():h.weight.copy_(torch.tensor([[1.,-2.,3.],[-1.,4.,2.]]))
        for p in h.parameters():p.requires_grad_(False)
        return h
    def test_ties_are_fractional_and_not_assigned_entirely_to_first_frame(self):
        x=torch.zeros(1,16,3);h=self.head();r=pooling_trace(x,h,torch.tensor([0]),torch.tensor([1]))
        self.assertEqual(r['first_winner'].tolist(),[[0,0,0]])
        self.assertEqual(r['tie_counts'].tolist(),[[16,16,16]])
        torch.testing.assert_close(r['fractional_pool_share'],torch.full((1,16),1/16,dtype=torch.float64),rtol=0,atol=0)
    def test_class_gradient_is_local_head_sensitivity_and_parameters_stay_unchanged(self):
        x=torch.zeros(1,16,3);x[0,2,0]=5;x[0,8,1]=4;x[0,12,2]=7;h=self.head();before=h.weight.detach().clone()
        r=pooling_trace(x,h,torch.tensor([0]),torch.tensor([1]))
        self.assertEqual(r['first_winner'].tolist(),[[2,8,12]])
        self.assertEqual(r['truth_absolute_logit_gradient_by_frame'][0,[2,8,12]].tolist(),[1.,2.,3.])
        self.assertEqual(r['predicted_absolute_logit_gradient_by_frame'][0,[2,8,12]].tolist(),[1.,4.,2.])
        self.assertTrue(torch.equal(before,h.weight));self.assertIsNone(h.weight.grad)
    def test_batch_targets_do_not_mix_between_samples(self):
        x=torch.zeros(2,16,3);x[0,8,:]=1;x[1,10,:]=1;h=self.head()
        r=pooling_trace(x,h,torch.tensor([0,1]),torch.tensor([1,0]))
        self.assertEqual(r['truth_absolute_logit_gradient_by_frame'].sum(1).tolist(),[6.,7.])
        self.assertEqual(r['truth_absolute_logit_gradient_by_frame'][0].argmax().item(),8)
        self.assertEqual(r['truth_absolute_logit_gradient_by_frame'][1].argmax().item(),10)

if __name__=='__main__':unittest.main()
