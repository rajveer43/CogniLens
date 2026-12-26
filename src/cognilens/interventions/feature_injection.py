"""Add a direction to the residual stream, sized relative to the residual's own norm."""

from __future__ import annotations

import torch

from cognilens.interventions.base import Edit, unit


def inject(direction: torch.Tensor, strength: float) -> Edit:
    v = unit(direction)
    if len(v) != 1:
        raise ValueError("Inject one direction at a time.")
    return lambda hidden: hidden + strength * hidden.norm(dim=-1, keepdim=True) * v[0].to(hidden.device)
