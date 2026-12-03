"""Regressions against the exact pinned upstream train-method AST."""
import ast,hashlib,logging
from pathlib import Path
from types import SimpleNamespace
import unittest,torch
from gar_models.native_epoch_capture import NativeEpochCapture

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'runs/g03-replay-diagnosis-20261031/classification_trainer.py'
if not SOURCE.exists():
    SOURCE=Path('/data/fs201484/tg12829/software/opensportslib-gar/opensportslib/core/trainer/classification_trainer.py')

def pinned_train():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='123390749047bd78a50154bf81f97edda44ec19288247a6c2ed73ef58d8f430e'
    cls=next(n for n in ast.parse(SOURCE.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='BaseTrainerClassification')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='train')
    scope=dict(torch=torch,logging=logging,dist=SimpleNamespace(is_initialized=lambda:False),wandb=SimpleNamespace(run=None),tqdm=SimpleNamespace(tqdm=lambda **kw:SimpleNamespace(close=lambda:None)))
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(SOURCE),'exec'),scope);return scope['train']

def simulate(observe,terminal):
    torch.manual_seed(42);model=torch.nn.Linear(1,1,bias=False);model.weight.data.zero_()
    optimizer=torch.optim.SGD(model.parameters(),lr=.01)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',patience=0,min_lr=.001 if terminal else 1e-8)
    class Loader(list):sampler=None
    trainer=SimpleNamespace(rank=0,monitor='balanced_accuracy',mode='max',max_epochs=3,model=model,optimizer=optimizer,scheduler=scheduler,revert_on_lr_reduction=True,_best_model_state=None,train_loader=Loader([0]),val_loader=Loader([0]),device='cpu')
    records=[];saved={}
    def epoch(loader,number,train,**kwargs):
        if train:
            with torch.no_grad():model.weight.add_(1)
            return None,None,0.,dict(balanced_accuracy=0.)
        records.append((number,float(model.weight.detach().item())))
        return None,None,[1.,1.5,1.6][number-1],dict(balanced_accuracy=[.5,.7,.6][number-1])
    def save(filename,number,**kwargs):
        saved[number]=dict(epoch=number,monitor='balanced_accuracy',mode='max',best_metric=trainer.best_metric,state_dict={k:v.detach().clone() for k,v in model.state_dict().items()});return 'epoch-'+str(number)
    trainer._run_epoch=epoch;trainer._save_checkpoint=save;capture=NativeEpochCapture()
    if observe:
        with capture.installed(trainer):pinned_train()(trainer)
        assert trainer._run_epoch is epoch
    else:pinned_train()(trainer)
    selected=saved[int(trainer.best_checkpoint_path.split('-')[-1])]
    if observe:capture.select_native(selected)
    return records,saved,capture,torch.get_rng_state().clone()

class NativeLoopTests(unittest.TestCase):
    def check_case(self,terminal):
        old,saved,_,rng=simulate(False,terminal);new,again,capture,rng2=simulate(True,terminal)
        self.assertEqual(old,new);self.assertTrue(torch.equal(rng,rng2));self.assertEqual(saved.keys(),again.keys())
        for epoch in saved:self.assertTrue(torch.equal(saved[epoch]['state_dict']['weight'],again[epoch]['state_dict']['weight']))
        self.assertEqual(capture.epoch,1 if terminal else 2)
        self.assertEqual(float(capture.state_dict['weight'].item()),1 if terminal else 2)
        if terminal:self.assertGreater(capture.observations[2]['metric'],capture.metric)
        else:self.assertEqual(float(saved[2]['state_dict']['weight'].item()),1)
    def test_original_terminal_early_stop(self):self.check_case(True)
    def test_original_rollback_before_save(self):self.check_case(False)

if __name__=='__main__':unittest.main()
