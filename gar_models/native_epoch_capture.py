"""Observe all validated states; the original trainer alone selects the epoch."""
import math
from .validation_capture import ValidationCapture


class NativeEpochCapture(ValidationCapture):
    def __init__(self):
        super().__init__();self.observations={}

    def observe(self,model,epoch,loss,metrics):
        epoch=int(epoch);metric=float(metrics[self.monitor])
        if epoch in self.observations or not math.isfinite(metric):raise ValueError('Invalid validation observation')
        self.observations[epoch]=dict(metric=metric,state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})

    def select_native(self,state):
        if state['monitor']!=self.monitor or state['mode']!=self.mode:raise ValueError('Native selection mismatch')
        epoch=int(state['epoch']);record=self.observations[epoch]
        if abs(float(state['best_metric'])-record['metric'])>1e-12:raise ValueError('Native metric does not match its validated epoch')
        self.epoch=epoch;self.metric=record['metric'];self.state_dict=record['state_dict']
        return dict(native_epoch=epoch,last_observed_epoch=max(self.observations),observed_epochs=len(self.observations),selection='Original trainer returned epoch; no observer-selected replacement')
