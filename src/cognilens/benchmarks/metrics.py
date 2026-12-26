"""Readout and calibration metrics. There is deliberately no combined or "consciousness" score."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def first_rank(labels: Sequence[str], targets: Sequence[str]) -> int | None:
    """1-based rank of the first label naming a target, or ``None`` if it is not in the list."""
    wanted = {t.strip().lower() for t in targets}
    return next((i for i, label in enumerate(labels, 1) if label.strip().lower() in wanted), None)


def recall_at_k(ranks: Sequence[int | None], k: int) -> float:
    if not ranks:
        raise ValueError("No ranks to score.")
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def ndcg_at_k(ranks: Sequence[int | None], k: int) -> float:
    """NDCG with one relevant item per query."""
    if not ranks:
        raise ValueError("No ranks to score.")
    return sum(1 / math.log2(r + 1) for r in ranks if r is not None and r <= k) / len(ranks)


def classification(predicted: Sequence[bool], actual: Sequence[bool]) -> dict[str, float | None]:
    """Accuracy, precision, recall and F1. Undefined ratios are ``None``, not zero."""
    p, a = np.asarray(predicted, bool), np.asarray(actual, bool)
    if p.shape != a.shape or not len(p):
        raise ValueError("Predictions and labels need equal, non-zero lengths.")
    hit = int((p & a).sum())
    precision = hit / int(p.sum()) if p.any() else None
    recall = hit / int(a.sum()) if a.any() else None
    f1 = None if precision is None or recall is None else 2 * hit / int(p.sum() + a.sum())
    return {"accuracy": float((p == a).mean()), "precision": precision, "recall": recall, "f1": f1}


def calibration_error(confidence: Sequence[float], correct: Sequence[bool], bins: int = 10) -> float:
    """Expected calibration error over equal-width bins."""
    c, y = np.asarray(confidence, float), np.asarray(correct, float)
    if c.shape != y.shape or not len(c) or (c < 0).any() or (c > 1).any():
        raise ValueError("Confidences must lie in [0, 1] and match the labels.")
    index = np.minimum((c * bins).astype(int), bins - 1)
    return float(sum((index == b).mean() * abs(c[index == b].mean() - y[index == b].mean()) for b in set(index)))
