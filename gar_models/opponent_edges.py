"""G07 fixed sparse topology: at most one extra incoming opponent per player."""
import numpy as np
import torch

RADIUS_METERS=5.0
TIE_SQUARED_METERS=1e-8

def add_opponent_edges(x,edges,mode):
    if mode not in ('control','opponents'):raise ValueError('Unknown topology mode')
    if mode=='control':return edges
    if x.device.type!='cpu' or edges.device.type!='cpu':raise ValueError('Apply topology in CPU dataset, after augmentation')
    if x.ndim!=2 or x.shape[1]!=8 or edges.ndim!=2 or edges.shape[0]!=2 or edges.dtype!=torch.long:raise ValueError('Expected original graph')
    a=x.detach().numpy();xy=a[:,:2].astype(np.float64)*[85.,50.]
    valid=np.isfinite(xy).all(1)&(a[:,0]!=-2)&(a[:,2]==0)&(((a[:,3]==1)&(a[:,4]==0))|((a[:,3]==0)&(a[:,4]==1)))
    opponents=valid[:,None]&valid[None,:]&(a[:,3,None]!=a[None,:,3])
    d2=((xy[:,None,:]-xy[None,:,:])**2).sum(2);d2[~opponents]=np.inf
    if len(a)==0:return edges
    nearest=d2.argmin(1);best=d2[np.arange(len(a)),nearest]
    ties=np.isclose(d2,best[:,None],rtol=0,atol=TIE_SQUARED_METERS).sum(1)
    targets=np.flatnonzero(np.isfinite(best)&(best<=RADIUS_METERS**2+1e-5)&(ties==1))
    existing=set(map(tuple,edges.T.tolist()))
    extra=[(int(nearest[t]),int(t)) for t in targets if (int(nearest[t]),int(t)) not in existing]
    if not extra:return edges
    # Preserve old message order; append only previously absent directed pairs.
    return torch.cat([edges,torch.tensor(extra,dtype=torch.long).T],dim=1)

def build_model(config,device,mode):
    from opensportslib.models.base.tracking import TrackingModel
    if mode not in ('control','opponents'):raise ValueError('Unknown topology mode')
    return TrackingModel(config,device).to(device)
