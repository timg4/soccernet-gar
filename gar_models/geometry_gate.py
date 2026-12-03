"""G06 technical prototype: geometry gates on original GIN messages only."""
from contextvars import ContextVar
import torch
from torch import nn

_WEIGHTS = ContextVar('sngar_geometry_weights', default=None)

def edge_features(x, edges, mode):
    if mode not in ('geometry','zero'): raise ValueError('Unknown gate input mode')
    if x.ndim!=2 or x.shape[1]!=8 or edges.ndim!=2 or edges.shape[0]!=2:
        raise ValueError('Expected original 8-feature graph input')
    if edges.dtype!=torch.long or edges.is_sparse: raise ValueError('Dense int64 edge index required')
    if edges.numel() and (edges.min()<0 or edges.max()>=len(x)): raise ValueError('Invalid endpoint')
    xy=x[:,:2]*x.new_tensor([85.,50.])
    relative=xy[edges[0]]-xy[edges[1]]
    result=torch.cat([relative,relative.norm(dim=1,keepdim=True)],dim=1)/100.
    if not torch.isfinite(result).all(): raise ValueError('Nonfinite edge geometry')
    return result if mode=='geometry' else torch.zeros_like(result)

class GeometryTracking(nn.Module):
    """Wrap pinned model without changing its backbone, normalization or readout."""
    def __init__(self, base, mode):
        super().__init__()
        from torch_geometric.nn import GINConv
        if mode not in ('geometry','zero'): raise ValueError('Unknown gate input mode')
        self.base=base; self.mode=mode
        layers=base.backbone.gcn_layers
        if len(layers)!=20 or any(type(l.conv) is not GINConv or l.conv.aggr not in ('add','sum') for l in layers):
            raise ValueError('Expected pinned 20-layer original SUM GIN')
        if any(getattr(l,'ckpt_grad',False) for l in layers):
            raise ValueError('Gradient checkpointing requires a separate context implementation')
        # Preserve RNG for the existing model/trainer; initialize only last linear to zero.
        with torch.random.fork_rng(devices=[]):
            self.gate=nn.Sequential(nn.Linear(3,16),nn.ReLU(),nn.Linear(16,1))
            nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
        if sum(p.numel() for p in self.gate.parameters())!=81:raise AssertionError('Gate size')
        self._hook_handles=[l.conv.register_message_forward_hook(self._message) for l in layers]

    @staticmethod
    def _message(module, inputs, output):
        weights=_WEIGHTS.get()
        if weights is None or weights.shape!=(len(output),1):
            raise RuntimeError('Geometry messages require a matching forward context')
        return output*weights

    def forward(self,batch):
        weights=1+torch.tanh(self.gate(edge_features(batch['x'],batch['edge_index'],self.mode)))
        token=_WEIGHTS.set(weights)
        try:return self.base(batch)
        finally:_WEIGHTS.reset(token)

def build_model(config,device,mode):
    from opensportslib.models.base.tracking import TrackingModel
    return GeometryTracking(TrackingModel(config,device),mode).to(device)
