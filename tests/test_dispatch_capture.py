import unittest
import torch
from gar_models.validation_capture import ValidationCapture
from gar_models.dispatch_capture import capture_dispatch,prediction_difference


class DispatchTests(unittest.TestCase):
    def test_original_call_inheritance_and_exception_restore(self):
        class Parent:
            def train(self):
                result=self._run_epoch(None,1,train=False,set_name='valid')
                with torch.no_grad(): self.model.weight.add_(10)
                return result
        class Child(Parent): pass
        trainer=Child();trainer.monitor='balanced_accuracy';trainer.mode='max'
        trainer.model=torch.nn.Linear(1,1,bias=False);trainer.model.weight.data.fill_(2)
        trainer._run_epoch=lambda *a,**kw:(None,None,1.,{'balanced_accuracy':.5})
        original=trainer._run_epoch;capture=ValidationCapture()
        with capture_dispatch(Child,capture) as calls:
            result=trainer.train();self.assertEqual(len(calls),1)
            with self.assertRaises(ValueError):trainer.train()
        self.assertNotIn('train',Child.__dict__);self.assertIs(trainer._run_epoch,original)
        self.assertEqual(capture.state_dict['weight'].item(),2.)
        self.assertEqual(trainer.model.weight.item(),12.)
        with self.assertRaises(RuntimeError):
            with capture_dispatch(Child,ValidationCapture()):raise RuntimeError('fixture')
        self.assertNotIn('train',Child.__dict__)

    def test_replay_gate_and_duplicate_protection(self):
        def doc(value,label='PASS'):
            return {'data':[{'id':'train_a','labels':{'action':{'label':label,'confidence':value}}}]}
        self.assertTrue(prediction_difference(doc(.5),doc(.5+5e-7))['passed'])
        self.assertFalse(prediction_difference(doc(.5),doc(.5+2e-6))['passed'])
        self.assertFalse(prediction_difference(doc(.5),doc(.5,'OUT'))['passed'])
        bad=doc(.5);bad['data']*=2
        with self.assertRaises(ValueError):prediction_difference(bad,doc(.5))
        with self.assertRaises(ValueError):prediction_difference(doc(float('nan')),doc(.5))


if __name__=='__main__':unittest.main()
