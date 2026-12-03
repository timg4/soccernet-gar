"""Regression for premature G08 post-training capture guard; no model fitting."""
import ast,unittest
from pathlib import Path
import torch
from gar_models.native_epoch_capture import NativeEpochCapture
ROOT=Path(__file__).resolve().parents[1]
OLD='assert native.is_relative_to(run) and len(calls)==1 and capture.state_dict is not None'
NEW='assert native.is_relative_to(run) and len(calls)==1 and capture.observations'

def guard(capture,native=None,calls=None):
    tree=ast.parse((ROOT/'scripts/readout_execution.py').read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_one')
    node=next(n for n in function.body if isinstance(n,ast.Assert) and 'native.is_relative_to' in ast.unparse(n))
    scope=dict(capture=capture,native=native or ROOT/'runs/example/model.pt',run=ROOT/'runs/example',calls=[0] if calls is None else calls)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'corrected-real-guard','exec'),scope)

class LaunchTests(unittest.TestCase):
    def test_exact_single_guard_change(self):
        original=(ROOT/'scripts/readout_experiment.py').read_text()
        repaired=(ROOT/'scripts/readout_execution.py').read_text()
        self.assertEqual(original.count(OLD),1);self.assertEqual(original.replace(OLD,NEW),repaired)
    def test_observation_before_native_selection_is_valid(self):
        capture=NativeEpochCapture();m=torch.nn.Linear(1,1)
        capture.observe(m,1,0,dict(balanced_accuracy=.6));self.assertIsNone(capture.state_dict)
        guard(capture);capture.select_native(dict(epoch=1,monitor='balanced_accuracy',mode='max',best_metric=.6))
        self.assertIsNotNone(capture.state_dict)
    def test_no_observation_rejected(self):
        with self.assertRaises(AssertionError):guard(NativeEpochCapture())
    def test_foreign_path_and_multiple_dispatch_rejected(self):
        capture=NativeEpochCapture();capture.observe(torch.nn.Linear(1,1),1,0,dict(balanced_accuracy=.6))
        with self.assertRaises(AssertionError):guard(capture,native=ROOT/'different/model.pt')
        with self.assertRaises(AssertionError):guard(capture,calls=[0,1])
if __name__=='__main__':unittest.main()
