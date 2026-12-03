"""Prepared Q03 feature adapter; no training or upstream modifications."""
from __future__ import annotations
import torch
from torch import nn
from torch.utils.data import Dataset

STATES='VEMU'  # visible, estimated, missing, unknown


def append_ball_quality(features, trace, variant):
    if features.shape!=(16,23,8) or not features.is_floating_point():
        raise ValueError('Expected canonical 16 x 23 x 8 floating features')
    if len(trace)!=16 or set(trace)-set(STATES):raise ValueError('Invalid native source trace')
    if variant not in ('constant','real'):raise ValueError('Unknown comparison variant')
    present=torch.tensor([flag!='M' for flag in trace],device=features.device)
    if not torch.equal(features[:,0,2]==1,present):
        raise ValueError('Ball missingness does not align with native quality frames')
    extra=features.new_zeros((16,23,4))
    if variant=='constant':extra[:,0,0]=1
    else:
        indices=torch.tensor([STATES.index(flag) for flag in trace],device=features.device)
        extra[torch.arange(16,device=features.device),0,indices]=1
    return torch.cat((features,extra),dim=-1)


class BallQualityDataset(Dataset):
    """Append after reference augmentation/normalization and edge construction."""
    def __init__(self,reference,trace_by_id,variant):
        if variant not in ('constant','real'):raise ValueError('Unknown comparison variant')
        self.reference,self.trace_by_id,self.variant=reference,trace_by_id,variant

    def __len__(self):return len(self.reference)

    @property
    def label_map(self):return self.reference.label_map

    def num_classes(self):return self.reference.num_classes()

    def get_sample_weights(self):return self.reference.get_sample_weights()

    def get_class_weights(self,*args,**kwargs):return self.reference.get_class_weights(*args,**kwargs)

    def __getitem__(self,index):
        item=dict(self.reference[index])
        # Only a quality trace is allowed through the lookup, never labels/IDs as features.
        trace=self.trace_by_id[item['id']]
        features=torch.stack([g.x for g in item['graphs']])
        extended=append_ball_quality(features,trace,self.variant)
        graphs=[]
        for i,graph in enumerate(item['graphs']):
            cloned=graph.clone();cloned.x=extended[i];graphs.append(cloned)
        return dict(item,graphs=graphs)


class BallQualityTrackingModel(nn.Module):
    """Expand only the input projection; shared weights and initial function match."""
    def __init__(self,reference):
        super().__init__()
        old=reference.backbone.node_encoder
        if not isinstance(old,nn.Linear) or old.in_features!=8:
            raise ValueError('Expected the canonical reference input projection')
        devices=[old.weight.device.index] if old.weight.is_cuda else []
        # Keep later dropout/sampling RNG sequences unchanged by module allocation.
        with torch.random.fork_rng(devices=devices):
            projection=nn.Linear(12,old.out_features,bias=old.bias is not None,
                                 device=old.weight.device,dtype=old.weight.dtype)
        with torch.no_grad():
            projection.weight.zero_();projection.weight[:,:8].copy_(old.weight)
            if old.bias is not None:projection.bias.copy_(old.bias)
        reference.backbone.node_encoder=projection
        self.reference=reference

    def forward(self,batch):
        if batch['x'].shape[-1]!=12:raise ValueError('Expected eight position plus four quality channels')
        return self.reference(batch)
