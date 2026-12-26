"""Replace residuals, or only their component in chosen directions, with those of another prompt."""

from __future__ import annotations

import torch

from cognilens.interventions.base import Edit, orthonormal


def patch(source: torch.Tensor, directions: torch.Tensor | None = None) -> Edit:
    """``source`` is ``[1, positions, hidden]``, aligned with the edited positions."""
    basis = None if directions is None else orthonormal(directions)

    def edit(hidden: torch.Tensor) -> torch.Tensor:
        if source.shape != hidden.shape:
            raise ValueError(f"The source has shape {tuple(source.shape)} but the target {tuple(hidden.shape)}; "
                             "patch prompts of equal token length, or choose aligned positions.")
        new = source.to(hidden)
        if basis is None:
            return new
        b = basis.to(hidden.device)
        return hidden + (new - hidden) @ b.T @ b
    return edit
