"""Agreement and uncertainty statistics, implemented from first principles (no numpy).

These answer the question every evaluation team asks: *can we trust the judge?*
"""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Callable, Hashable, Sequence


def _check_pairs(a: Sequence, b: Sequence) -> None:
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    if not a:
        raise ValueError("need at least one rating")


def percent_agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    _check_pairs(a, b)
    return sum(x == y for x, y in zip(a, b)) / len(a)


def cohens_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Chance-corrected agreement between two raters on nominal labels.

    kappa = (p_o - p_e) / (1 - p_e). Returns 1.0 when both raters use one identical label.
    """
    _check_pairs(a, b)
    n = len(a)
    p_o = percent_agreement(a, b)
    ca, cb = Counter(a), Counter(b)
    p_e = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    if math.isclose(p_e, 1.0):
        return 1.0 if math.isclose(p_o, 1.0) else 0.0
    return (p_o - p_e) / (1 - p_e)


def quadratic_weighted_kappa(a: Sequence[int], b: Sequence[int],
                             min_rating: int | None = None, max_rating: int | None = None) -> float:
    """Weighted kappa for ordinal scores (e.g. 1-5 Likert). Near-misses are penalised less."""
    _check_pairs(a, b)
    lo = min(min(a), min(b)) if min_rating is None else min_rating
    hi = max(max(a), max(b)) if max_rating is None else max_rating
    k = hi - lo + 1
    if k == 1:
        return 1.0
    n = len(a)
    observed = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        observed[x - lo][y - lo] += 1
    hist_a = [sum(row) for row in observed]
    hist_b = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            expected = hist_a[i] * hist_b[j] / n
            num += w * observed[i][j]
            den += w * expected
    return 1.0 if den == 0 else 1.0 - num / den


def _ranks(values: Sequence[float]) -> list[float]:
    """Average ranks (1-based), ties share the mean rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for t in range(i, j + 1):
            ranks[order[t]] = avg
        i = j + 1
    return ranks


def pearson(a: Sequence[float], b: Sequence[float]) -> float:
    _check_pairs(a, b)
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    va = math.sqrt(sum((x - ma) ** 2 for x in a))
    vb = math.sqrt(sum((y - mb) ** 2 for y in b))
    if va == 0 or vb == 0:
        return float("nan")
    return cov / (va * vb)


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Rank correlation, robust to a judge that is consistently harsher or kinder."""
    return pearson(_ranks(a), _ranks(b))


def bootstrap_ci(values: Sequence[float], stat: Callable[[Sequence[float]], float] | None = None,
                 *, n_resamples: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Percentile bootstrap: (point estimate, lower, upper)."""
    if not values:
        raise ValueError("need at least one value")
    stat = stat or (lambda v: sum(v) / len(v))
    rng = random.Random(seed)
    n = len(values)
    samples = sorted(stat([values[rng.randrange(n)] for _ in range(n)]) for _ in range(n_resamples))
    lo = samples[int((alpha / 2) * n_resamples)]
    hi = samples[min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))]
    return stat(values), lo, hi


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], *, n_resamples: int = 2000,
                          seed: int = 0) -> tuple[float, float]:
    """Mean(a - b) and the fraction of resamples where b >= a (a one-sided bootstrap p-value).

    Use it to answer 'is model A really better than model B on this task set?'
    """
    _check_pairs(a, b)
    diffs = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    n = len(diffs)
    not_better = 0
    for _ in range(n_resamples):
        if sum(diffs[rng.randrange(n)] for _ in range(n)) <= 0:
            not_better += 1
    return sum(diffs) / n, not_better / n_resamples


def interpret_kappa(k: float) -> str:
    """Landis & Koch (1977) bands."""
    if math.isnan(k):
        return "undefined"
    for bound, label in ((0.0, "poor"), (0.2, "slight"), (0.4, "fair"),
                         (0.6, "moderate"), (0.8, "substantial")):
        if k <= bound:
            return label
    return "almost perfect"
