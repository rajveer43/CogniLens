"""Comparing lenses and layers."""

from __future__ import annotations

from collections.abc import Sequence

import torch


def mean_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1).mean().item()


def topk_overlap(a: Sequence[str], b: Sequence[str]) -> float:
    """Jaccard overlap of readout labels, ignoring case and spacing, so token and phrase lenses can be compared."""
    left, right = ({x.strip().lower() for x in side} - {""} for side in (a, b))
    return len(left & right) / len(left | right) if left | right else 0.0


def persistence(hits_by_layer: dict[int, bool]) -> int:
    """Longest run of consecutive measured layers at which a concept is read out."""
    longest = current = 0
    for layer in sorted(hits_by_layer):
        current = current + 1 if hits_by_layer[layer] else 0
        longest = max(longest, current)
    return longest


def stability(vectors: torch.Tensor) -> float:
    """Mean pairwise cosine of one concept's vectors across contexts."""
    if len(vectors) < 2:
        raise ValueError("Stability needs at least two vectors.")
    unit = torch.nn.functional.normalize(vectors.float(), dim=-1)
    n = len(unit)
    return ((unit @ unit.T).sum() - n).item() / (n * (n - 1))
