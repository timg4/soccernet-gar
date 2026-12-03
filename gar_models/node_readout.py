"""G08: learned node weighting at the original spatial readout only."""
import torch
from torch import nn
from torch_geometric.nn import GINConv,global_mean_pool
from torch_geometric.utils import scatter


class ReadoutTracking(nn.Module):
    def __init__(self,base,mode):
        super().__init__()
        if mode not in ('uniform','attention'):raise ValueError('Unknown spatial readout')
        layers=base.backbone.gcn_layers
        if base.backbone.conv_type!='gin' or len(layers)!=20 or any(type(l.conv) is not GINConv or l.conv.aggr not in ('add','sum') for l in layers):
            raise ValueError('Expected pinned original 20-layer SUM GIN')
        self.base=base;self.mode=mode
        # No bias: a common scalar bias cancels in normalized attention.
        with torch.random.fork_rng(devices=[]):
            self.score=nn.Linear(64,1,bias=False);nn.init.zeros_(self.score.weight)

    def pool(self,h,assignment):
        mean=global_mean_pool(h,assignment)
        scores=self.score(h if self.mode=='attention' else torch.zeros_like(h))
        maxima=scatter(scores,assignment,dim=0,dim_size=len(mean),reduce='max')
        gates=(scores-maxima[assignment]).exp()
        relative=gates/global_mean_pool(gates,assignment)[assignment]
        # Algebraically softmax-weighted pooling. Centering makes zero scores
        # exactly the existing mean, without an inference-only special case.
        return mean+global_mean_pool((relative-1)*h,assignment)

    def forward(self,batch):
        if batch['seq_len']!=16:raise ValueError('G08 retains original16timepoints')
        assignment=batch['batch'];graphs=int(batch['batch_size'])*int(batch['seq_len'])
        if assignment.dtype!=torch.long or assignment.numel()!=len(batch['x']):raise ValueError('Invalid node assignment')
        counts=torch.bincount(assignment,minlength=graphs)
        if counts.shape!=(graphs,) or not bool((counts==23).all()):raise ValueError('Retain all23original slots per graph')
        backbone=self.base.backbone
        h=backbone.node_encoder(batch['x'])
        for layer in backbone.gcn_layers:h=layer(h,batch['edge_index'])
        graph=self.pool(h,assignment)
        temporal=self.base.neck(graph.view(int(batch['batch_size']),int(batch['seq_len']),-1))
        return self.base.head(temporal)


def build_model(config,device,mode):
    from opensportslib.models.base.tracking import TrackingModel
    return ReadoutTracking(TrackingModel(config,device),mode).to(device)
