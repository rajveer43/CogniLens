"""Paired statistics. Every function drops nothing silently: missing values are an error."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import binomtest


def _paired(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or a.ndim != 1 or not len(a):
        raise ValueError(f"Paired samples need equal, non-zero lengths; got {a.shape} and {b.shape}.")
    if not np.isfinite(a - b).all():
        raise ValueError("Paired samples contain missing or infinite values; remove those pairs explicitly.")
    return a - b


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    n: int
    confidence: float


def bootstrap_mean(values: Sequence[float], samples: int = 2000, confidence: float = 0.95, seed: int = 0) -> Interval:
    values = _paired(values, np.zeros(len(values)))
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(values, len(values)).mean() for _ in range(samples)])
    tail = (1 - confidence) / 2
    return Interval(float(values.mean()), *map(float, np.quantile(means, [tail, 1 - tail])), len(values), confidence)


def stratified_bootstrap_mean(groups: Sequence[Sequence[float]], samples: int = 2000, confidence: float = 0.95,
                              seed: int = 0) -> Interval:
    """Mean of the group means, resampling within each group so every group keeps equal weight."""
    groups = [_paired(g, np.zeros(len(g))) for g in groups]
    rng = np.random.default_rng(seed)
    means = np.mean([[rng.choice(g, len(g)).mean() for _ in range(samples)] for g in groups], axis=0)
    tail = (1 - confidence) / 2
    return Interval(float(np.mean([g.mean() for g in groups])), *map(float, np.quantile(means, [tail, 1 - tail])),
                    sum(map(len, groups)), confidence)


def paired_bootstrap(a, b, samples: int = 2000, confidence: float = 0.95, seed: int = 0) -> Interval:
    """Percentile interval for ``mean(a - b)``."""
    return bootstrap_mean(_paired(a, b), samples, confidence, seed)


def paired_permutation(a, b, samples: int = 10000, seed: int = 0) -> float:
    """Two-sided sign-flip test of ``mean(a - b) = 0``: exact up to 12 pairs, sampled beyond."""
    difference = _paired(a, b)
    n, observed = len(difference), abs(difference.mean())
    if n <= 12:
        signs = 1 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
        return float((np.abs((signs * difference).mean(1)) >= observed - 1e-12).mean())
    signs = np.random.default_rng(seed).choice([-1, 1], (samples, n))
    return float(((np.abs((signs * difference).mean(1)) >= observed - 1e-12).sum() + 1) / (samples + 1))


def mcnemar(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Exact McNemar test on paired correctness."""
    difference = _paired(np.asarray(a, float), np.asarray(b, float))
    only_a, only_b = int((difference > 0).sum()), int((difference < 0).sum())
    return 1.0 if only_a + only_b == 0 else float(binomtest(only_a, only_a + only_b).pvalue)


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p_values, float)
    order, adjusted, running = np.argsort(p), np.empty(len(p)), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[index]))
        adjusted[index] = running
    return adjusted.tolist()


def cohens_dz(a, b) -> float | None:
    """Paired standardized effect; ``None`` when the differences do not vary."""
    difference = _paired(a, b)
    if len(difference) < 2 or difference.std(ddof=1) < 1e-12:
        return None
    return float(difference.mean() / difference.std(ddof=1))
