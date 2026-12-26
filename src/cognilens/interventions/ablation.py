"""Direction ablation: ``h' = h - sum_i (h . v_i) v_i`` over an orthonormal basis of the directions."""

from __future__ import annotations

import torch

from cognilens.interventions.base import Edit, orthonormal


def ablate(directions: torch.Tensor) -> Edit:
    basis = orthonormal(directions)

    def edit(hidden: torch.Tensor) -> torch.Tensor:
        b = basis.to(hidden.device)
        return hidden - hidden @ b.T @ b
    return edit
