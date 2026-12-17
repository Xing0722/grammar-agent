"""Small-sample statistics for the model comparison.

The evaluation sets are small (a few dozen questions), so a bare average says little.
Intervals come from a percentile bootstrap that resamples whole QUESTIONS, not single
runs: repeated runs of one question are correlated and must not count as independent.
"""
import random
from statistics import fmean

Groups = dict[str, list[float]]   # question id -> scores of every run of that question


def _per_question(groups: Groups) -> dict[str, float]:
    return {q: fmean(v) for q, v in groups.items() if v}


def _percentile_interval(samples: list[float], level: float) -> tuple[float, float]:
    samples = sorted(samples)
    lo = int((1 - level) / 2 * len(samples))
    hi = min(len(samples) - 1, int((1 + level) / 2 * len(samples)))
    return samples[lo], samples[hi]


def mean_ci(groups: Groups, n_boot: int = 2000, level: float = 0.95, seed: int = 0) -> tuple[float, float, float]:
    """(mean, low, high) of the per-question means."""
    scores = list(_per_question(groups).values())
    if not scores:
        raise ValueError("no scores")
    rng = random.Random(seed)
    boots = [fmean(rng.choices(scores, k=len(scores))) for _ in range(n_boot)]
    return (fmean(scores), *_percentile_interval(boots, level))


def paired_diff_ci(a: Groups, b: Groups, n_boot: int = 2000, level: float = 0.95,
                   seed: int = 0) -> tuple[float, float, float]:
    """(mean difference a - b, low, high) over the questions both models answered."""
    pa, pb = _per_question(a), _per_question(b)
    diffs = [pa[q] - pb[q] for q in pa.keys() & pb.keys()]
    if not diffs:
        raise ValueError("the two models share no questions")
    rng = random.Random(seed)
    boots = [fmean(rng.choices(diffs, k=len(diffs))) for _ in range(n_boot)]
    return (fmean(diffs), *_percentile_interval(boots, level))
