"""Observe validated weights before upstream LR rollback; never alter training."""
from contextlib import contextmanager
import math


class ValidationCapture:
    def __init__(self, monitor='balanced_accuracy', mode='max'):
        if mode not in ('max', 'min'): raise ValueError('Unsupported selection direction')
        self.monitor = monitor; self.mode = mode; self.epoch = None; self.state_dict = None
        self.metric = -math.inf if mode == 'max' else math.inf

    def observe(self, model, epoch, loss, metrics):
        metric = float(loss if self.monitor == 'loss' else metrics[self.monitor])
        if not math.isfinite(metric): raise ValueError('Nonfinite validation selection metric')
        if (metric > self.metric if self.mode == 'max' else metric < self.metric):
            self.state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            self.epoch = int(epoch); self.metric = metric

    @contextmanager
    def installed(self, trainer):
        if trainer.monitor != self.monitor or trainer.mode != self.mode:
            raise ValueError('Capture selection must equal frozen trainer selection')
        original = trainer._run_epoch
        had_override = '_run_epoch' in trainer.__dict__
        previous_override = trainer.__dict__.get('_run_epoch')

        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            if kwargs.get('set_name') == 'valid' and kwargs.get('train') is False:
                epoch = kwargs['epoch'] if 'epoch' in kwargs else args[1]
                self.observe(trainer.model, epoch, result[2], result[3])
            return result

        trainer._run_epoch = wrapped
        try:
            yield self
        finally:
            if had_override: trainer._run_epoch = previous_override
            else: del trainer._run_epoch
