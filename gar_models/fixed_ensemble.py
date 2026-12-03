"""A fixed arithmetic mean of full probability vectors, with explicit class alignment."""
import numpy as np


def canonical_probabilities(probabilities, classes, canonical):
    classes, canonical = list(classes), list(canonical)
    if len(set(classes)) != len(classes) or len(set(canonical)) != len(canonical) or set(classes) != set(canonical):
        raise ValueError('Different or duplicate class mapping')
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != len(classes) or not len(p):
        raise ValueError('Invalid probability shape')
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(1), 1, atol=2e-6, rtol=0):
        raise ValueError('Invalid softmax probabilities')
    return p[:, [classes.index(c) for c in canonical]]


def equal_mixture(first, second):
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError('Equal aligned shapes required')
    return (first.astype(np.float64) + second.astype(np.float64)) / 2
