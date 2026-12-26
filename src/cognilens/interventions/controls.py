"""Control edits. A direction matters only if removing it does more than these do."""

from __future__ import annotations

import torch

from cognilens.interventions.ablation import ablate
from cognilens.interventions.base import Edit, orthonormal, unit


def random_directions(count: int, dim: int, seed: int) -> torch.Tensor:
    return unit(torch.randn(count, dim, generator=torch.Generator().manual_seed(seed)))


def random_ablation(count: int, dim: int, seed: int) -> Edit:
    """Same operation, random subspace. It usually removes far less norm than a chosen direction does."""
    return ablate(random_directions(count, dim, seed))


def norm_matched(directions: torch.Tensor, seed: int) -> Edit:
    """Change the residual by exactly the norm the real ablation removes, in a random orthogonal direction."""
    basis = orthonormal(directions)
    noise = random_directions(1, basis.shape[1], seed)[0]
    noise = unit(noise - noise @ basis.T @ basis)[0]

    def edit(hidden: torch.Tensor) -> torch.Tensor:
        removed = (hidden @ basis.to(hidden.device).T).norm(dim=-1, keepdim=True)
        return hidden - removed * noise.to(hidden.device)
    return edit


def sham() -> Edit:
    """The full hook path with no change; any effect is a bug."""
    return lambda hidden: hidden
