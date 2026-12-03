"""Install an observation-only capture around the dispatcher's one trainer call."""
from contextlib import contextmanager
import math


@contextmanager
def capture_dispatch(trainer_class, capture):
    inherited = 'train' not in trainer_class.__dict__
    original = trainer_class.train
    invocations = []

    def observed(trainer, *args, **kwargs):
        if invocations: raise ValueError('Exactly one training call allowed in capture scope')
        invocations.append(trainer)
        with capture.installed(trainer):
            return original(trainer, *args, **kwargs)

    trainer_class.train = observed
    try:
        yield invocations
    finally:
        if inherited: del trainer_class.train
        else: trainer_class.train = original


def prediction_difference(first, second):
    def index(document):
        rows=document['data']; out={r['id']:r['labels']['action'] for r in rows}
        if len(out)!=len(rows): raise ValueError('Duplicate prediction ID')
        if any(not math.isfinite(v['confidence']) or not 0<=v['confidence']<=1 for v in out.values()):
            raise ValueError('Invalid prediction confidence')
        return out
    a,b=index(first),index(second)
    if a.keys()!=b.keys() or not a: raise ValueError('Replay IDs must agree exactly')
    mismatches=sum(a[k]['label']!=b[k]['label'] for k in a)
    maximum=max(abs(a[k]['confidence']-b[k]['confidence']) for k in a)
    return dict(ids=len(a),label_mismatches=mismatches,max_confidence_difference=maximum,
                passed=mismatches==0 and maximum<=1e-6)
