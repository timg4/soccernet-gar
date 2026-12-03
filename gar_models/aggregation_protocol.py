"""Fixed four-cell game bootstrap for G03; each class has equal BA weight."""
import numpy as np

CELLS = ('original_sum', 'completed_sum', 'original_mean', 'completed_mean')
CONTRASTS = {
    'original_mean_vs_original_sum': (-1, 0, 1, 0),
    'completed_mean_vs_original_sum': (-1, 0, 0, 1),
    'completed_mean_vs_completed_sum': (0, -1, 0, 1),
    'interaction': (1, -1, -1, 1),
}
CANDIDATES = ('original_mean_vs_original_sum', 'completed_mean_vs_original_sum')


def bootstrap_counts(support, correct, repeats=10000, seed=20261030):
    support = np.asarray(support, dtype=np.int64)
    correct = np.asarray(correct, dtype=np.int64)
    if support.ndim != 2 or support.shape[1] != 10 or correct.shape != (4, *support.shape):
        raise ValueError('Four cells and all ten classes required')
    if not (support >= 0).all() or not (correct >= 0).all() or not (correct <= support[None]).all() or not (support.sum(0) > 0).all():
        raise ValueError('Invalid class counts')
    if repeats < 1 or not len(support):
        raise ValueError('Positive repeats and game count required')
    rng = np.random.default_rng(seed); samples = []; invalid = 0
    for start in range(0, repeats, 256):
        games = rng.integers(len(support), size=(min(256, repeats-start), len(support)))
        denominators = support[games].sum(1)
        numerators = correct[:, games, :].sum(2)
        complete = (denominators > 0).all(1); invalid += int((~complete).sum())
        samples.append(100 * (numerators[:, complete] / denominators[complete]).mean(2).T)
    values = np.concatenate(samples, axis=0)
    result = dict(repeats=repeats, seed=seed, games=len(support), incomplete_class_repeats=invalid,
                  incomplete_class_fraction=invalid/repeats, comparisons={})
    for name, coefficients in CONTRASTS.items():
        delta = values @ np.asarray(coefficients)
        allowed = len(delta) > 0 and invalid/repeats <= .01
        result['comparisons'][name] = dict(
            interval_95=np.quantile(delta, [.025, .975]).tolist() if allowed else None,
            interval_97_5=np.quantile(delta, [.0125, .9875]).tolist() if allowed and name in CANDIDATES else None,
        )
    result['interpretation'] = ('Paired whole-game descriptive intervals of fixed predictions; 97.5% intervals for the two candidate-vs-E01 comparisons '
                                'use Bonferroni nominal 95% family coverage. Adaptive development/retraining uncertainty is not included.')
    return result
