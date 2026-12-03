"""Descriptive geometry of representations; no fitted thresholds or scores."""
import numpy as np


def representation_stats(values):
    x=np.asarray(values,dtype=np.float64)
    if x.ndim!=2 or not np.isfinite(x).all():raise ValueError('Finite node-by-channel matrix required')
    if len(x)<2:return None
    power=float(np.mean(np.sum(x*x,axis=1)))
    centered=x-x.mean(axis=0,keepdims=True)
    variance=float(np.mean(np.sum(centered*centered,axis=1)))
    norms=np.linalg.norm(x,axis=1);nonzero=norms>0
    cosine=None
    if nonzero.sum()>=2:
        unit=x[nonzero]/norms[nonzero,None];gram=unit@unit.T
        cosine=float((gram.sum()-np.trace(gram))/(len(unit)*(len(unit)-1)))
    def participation(a):
        singular=np.linalg.svd(a,compute_uv=False);energies=singular*singular
        return float(energies.sum()**2/(energies@energies)) if energies.sum()>0 else 0.0
    return dict(nodes=len(x),mean_l2_norm=float(norms.mean()),mean_pair_cosine=cosine,
                centered_variance=variance,centered_variance_fraction=variance/power if power else None,
                participation_rank=participation(x),centered_participation_rank=participation(centered))
