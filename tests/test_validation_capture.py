"""Reproduce the real pinned train-method ordering without football training."""
import ast
import hashlib
import logging
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch
from gar_models.validation_capture import ValidationCapture

SOURCE = Path(__file__).resolve().parents[1]/'runs/g03-replay-diagnosis-20261031/classification_trainer.py'


def pinned_train():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == '123390749047bd78a50154bf81f97edda44ec19288247a6c2ed73ef58d8f430e'
    cls = next(n for n in ast.parse(SOURCE.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'BaseTrainerClassification')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'train')
    scope = dict(torch=torch, logging=logging, dist=SimpleNamespace(is_initialized=lambda:False),
                 wandb=SimpleNamespace(run=None), tqdm=SimpleNamespace(tqdm=lambda **kw:SimpleNamespace(close=lambda:None)))
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(SOURCE), 'exec'), scope)
    return scope['train']


def simulate(capture=False):
    torch.manual_seed(42)
    model = torch.nn.Linear(1,1,bias=False); model.weight.data.zero_(); model.register_buffer('counter',torch.tensor(0))
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=0, min_lr=1e-8)
    recorded = []; saved = {}
    class Loader(list):
        sampler = None
    trainer = SimpleNamespace(rank=0, monitor='balanced_accuracy', mode='max', max_epochs=3, model=model,
                              optimizer=optimizer, scheduler=scheduler, revert_on_lr_reduction=True,
                              _best_model_state=None, train_loader=Loader([0]), val_loader=Loader([0]), device='cpu')
    def epoch(loader, number, train, **kwargs):
        if train:
            with torch.no_grad(): model.weight.add_(1); model.counter.add_(1)
            return None,None,0.,{'balanced_accuracy':0.}
        recorded.append((number,float(model.weight.detach().item()),int(model.counter)))
        return None,None,[1.,1.5,1.6][number-1],{'balanced_accuracy':[.5,.7,.6][number-1]}
    def save(filename, number, **kwargs):
        saved[number]={k:v.detach().clone() for k,v in model.state_dict().items()};return f'epoch-{number}'
    trainer._run_epoch=epoch;trainer._save_checkpoint=save
    observer=ValidationCapture()
    if capture:
        with observer.installed(trainer):pinned_train()(trainer)
        assert trainer._run_epoch is epoch
    else:pinned_train()(trainer)
    return trainer, recorded, saved, observer, torch.get_rng_state().clone()


class CaptureTests(unittest.TestCase):
    def test_real_upstream_loop_saves_older_state_under_new_epoch(self):
        trainer,recorded,saved,_,rng=simulate()
        self.assertEqual(recorded,[(1,1.,1),(2,2.,2),(3,2.,2)])
        self.assertEqual(float(saved[2]['weight'].item()),1.)
        self.assertEqual(int(saved[2]['counter']),1)

    def test_observer_preserves_trajectory_rng_and_original_checkpoints(self):
        base,records,saved,_,rng=simulate();candidate,new_records,new_saved,capture,new_rng=simulate(True)
        self.assertEqual(records,new_records);self.assertTrue(torch.equal(rng,new_rng))
        for epoch in saved:
            for key in saved[epoch]:self.assertTrue(torch.equal(saved[epoch][key],new_saved[epoch][key]))
        self.assertEqual(capture.epoch,2);self.assertEqual(capture.metric,.7)
        self.assertEqual(float(capture.state_dict['weight'].item()),2.)
        self.assertEqual(int(capture.state_dict['counter']),2)
        with torch.no_grad():candidate.model.weight.add_(100)
        self.assertEqual(float(capture.state_dict['weight'].item()),2.)


if __name__=='__main__':unittest.main()
