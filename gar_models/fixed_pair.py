"""Exact G04 fusion: two native class vectors, fixed50/50, alphabetical ties."""
import numpy as np

CLASSES=tuple(sorted(['PASS','PLAYER SUCCESSFUL TACKLE','OUT','HEADER','THROW IN','CROSS','FREE KICK','SHOT','GOAL','HIGH PASS']))

def align(probabilities,classes):
    a=np.asarray(probabilities);classes=list(classes)
    if len(classes)!=10 or len(set(classes))!=10 or set(classes)!=set(CLASSES):raise ValueError('Wrong semantic class schema')
    if a.ndim!=2 or a.shape[1]!=10 or not np.issubdtype(a.dtype,np.floating):raise ValueError('Expected floating Nx10 probabilities')
    if not np.isfinite(a).all() or (a<0).any() or (a>1).any() or not np.allclose(a.sum(1),1,rtol=0,atol=1e-5):raise ValueError('Invalid class probabilities')
    return a[:,[classes.index(c) for c in CLASSES]]

def fuse(sum_probabilities,sum_classes,mean_probabilities,mean_classes):
    a=align(sum_probabilities,sum_classes);b=align(mean_probabilities,mean_classes)
    if a.shape!=b.shape:raise ValueError('Components must cover the same ordered samples')
    return (a.astype('float64')+b.astype('float64'))/2

def predictions(ids,probabilities):
    ids=list(ids);p=align(probabilities,CLASSES)
    if len(ids)!=len(p) or len(set(ids))!=len(ids):raise ValueError('Unique matching IDs required')
    return {'data':[dict(id=sid,labels={'action':dict(label=CLASSES[int(i)],confidence=float(c))}) for sid,i,c in zip(ids,p.argmax(1),p.max(1),strict=True)]}
