from pathlib import Path
import sys,copy,unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'runs/graph-diagnosis-20261030/dependencies'))
import torch
from gar_models.node_readout import ReadoutTracking
from gar_models.native_epoch_capture import NativeEpochCapture

class ReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from diagnose_known_graph_layers import exact_classes,assemble
        torch.set_num_threads(1);scope,_,_=exact_classes()
        state=torch.load(ROOT/'runs/g07-results-20261102/s42-f0-control/checkpoint.pt',map_location='cpu',weights_only=True)
        cls.base=assemble(scope,state)
        torch.manual_seed(6);cls.batch=dict(x=torch.randn(368,8),edge_index=torch.stack([torch.arange(368),torch.arange(368)]),batch=torch.arange(16).repeat_interleave(23),batch_size=1,seq_len=16)

    def test_initial_train_eval_rng_strict_load(self):
        base=copy.deepcopy(self.base);rng=torch.get_rng_state().clone();model=ReadoutTracking(copy.deepcopy(base),'attention')
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(sum(v.numel() for v in model.parameters()),180574)
        for training in [False,True]:
            base.train(training);model.train(training)
            torch.manual_seed(10);expected=base(self.batch)
            torch.manual_seed(10);actual=model(self.batch)
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        loaded=ReadoutTracking(copy.deepcopy(self.base),'attention');loaded.load_state_dict(model.state_dict(),strict=True)
        model.eval();loaded.eval();torch.testing.assert_close(loaded(self.batch),model(self.batch),rtol=0,atol=0)

    def test_softmax_formula_graph_separation_and_gradient(self):
        model=ReadoutTracking(copy.deepcopy(self.base),'attention').double()
        h=torch.randn(46,64,dtype=torch.float64,requires_grad=True);assignment=torch.arange(2).repeat_interleave(23)
        model.pool(h,assignment).square().sum().backward();self.assertGreater(model.score.weight.grad.abs().sum(),0)
        with torch.no_grad():model.score.weight.copy_(torch.randn_like(model.score.weight)*.2)
        scores=model.score(h);expected=torch.stack([(scores[i:i+23].softmax(0)*h[i:i+23]).sum(0) for i in [0,23]])
        torch.testing.assert_close(model.pool(h,assignment),expected,rtol=1e-12,atol=1e-12)
        perm=torch.randperm(46);torch.testing.assert_close(model.pool(h[perm],assignment[perm]),expected,rtol=1e-12,atol=1e-12)
        shifted=h.detach().clone();shifted[23:]+=100
        torch.testing.assert_close(model.pool(shifted,assignment)[0],expected[0],rtol=1e-12,atol=1e-12)

    def test_uniform_and_missing_policy(self):
        model=ReadoutTracking(copy.deepcopy(self.base),'uniform').double()
        with torch.no_grad():model.score.weight.fill_(9)
        h=torch.randn(23,64,dtype=torch.float64);h[0]=0;h[7]=-2
        torch.testing.assert_close(model.pool(h,torch.zeros(23,dtype=torch.long)),h.mean(0,keepdim=True),rtol=1e-15,atol=1e-15)
        with self.assertRaises(ValueError):model(dict(self.batch,seq_len=48))

class CaptureTests(unittest.TestCase):
    def test_terminal_observation_cannot_replace_native_selection(self):
        m=torch.nn.Linear(2,1);capture=NativeEpochCapture();capture.observe(m,54,0,dict(balanced_accuracy=.76))
        original={k:v.clone() for k,v in m.state_dict().items()}
        with torch.no_grad():m.weight.add_(1)
        capture.observe(m,95,0,dict(balanced_accuracy=.77))
        proof=capture.select_native(dict(epoch=54,monitor='balanced_accuracy',mode='max',best_metric=.76))
        self.assertEqual(proof['native_epoch'],54)
        for k,v in original.items():self.assertTrue(torch.equal(v,capture.state_dict[k]))

    def test_rollback_capture_and_mismatch_rejection(self):
        m=torch.nn.Linear(2,1);capture=NativeEpochCapture();capture.observe(m,1,0,dict(balanced_accuracy=.7))
        with torch.no_grad():m.weight.add_(2)
        capture.observe(m,2,0,dict(balanced_accuracy=.8));validated=m.weight.clone()
        with torch.no_grad():m.weight.sub_(2)
        capture.select_native(dict(epoch=2,monitor='balanced_accuracy',mode='max',best_metric=.8))
        self.assertTrue(torch.equal(capture.state_dict['weight'],validated))
        with self.assertRaises(ValueError):capture.select_native(dict(epoch=2,monitor='balanced_accuracy',mode='max',best_metric=.9))

if __name__=='__main__':unittest.main()
