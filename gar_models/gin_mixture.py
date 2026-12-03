"""G04 output construction; retain checkpoint class priority for component ties."""
import numpy as np
from .fixed_ensemble import canonical_probabilities


def predictions(ids,probabilities,canonical,priority=None):
    ids=list(ids);canonical=list(canonical);priority=list(priority) if priority is not None else canonical
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate prediction IDs')
    p=canonical_probabilities(probabilities,canonical,canonical)
    if len(ids)!=len(p) or len(set(priority))!=len(priority) or set(priority)!=set(canonical):
        raise ValueError('Invalid IDs or tie priority')
    columns=np.asarray([canonical.index(c) for c in priority]);winners=columns[p[:,columns].argmax(1)]
    return {'data':[{'id':sid,'labels':{'action':{'label':canonical[int(k)],'confidence':float(p[i,k])}}}
                    for i,(sid,k) in enumerate(zip(ids,winners))]}
