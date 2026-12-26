"""Run a prompt with residual-stream edits and measure what changes in the model's output.

Only these results are causal evidence. Lens readouts are correlational.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import torch

from cognilens.activations.hooks import edit_residuals, record_residuals, resolve_layers
from cognilens.models.base import CogniModel

Edit = Callable[[torch.Tensor], torch.Tensor]


def unit(directions: torch.Tensor) -> torch.Tensor:
    """Rows scaled to unit length; a zero or non-finite direction is an error."""
    rows = torch.atleast_2d(directions).float()
    norms = rows.norm(dim=-1, keepdim=True)
    if not torch.isfinite(rows).all() or (norms < 1e-12).any():
        raise ValueError("Directions must be finite and non-zero.")
    return rows / norms


def orthonormal(directions: torch.Tensor) -> torch.Tensor:
    """An orthonormal basis (rows) of the span. Removing non-orthogonal directions in turn would not remove both."""
    _, values, basis = torch.linalg.svd(unit(directions).cpu(), full_matrices=False)
    return basis[values > 1e-5 * values[0]]


@dataclass
class Outcome:
    """Next-token behaviour after the prompt."""

    condition: str
    answer_logprob: float
    correct: bool
    top_token: int
    kl_from_baseline: float | None = None
    edit_norm: dict[int, float] = field(default_factory=dict)  # layer -> mean norm of the change
    residual_norm: dict[int, float] = field(default_factory=dict)  # layer -> mean norm before the edit
    evidence: str = "causal"

    def to_dict(self) -> dict:
        return asdict(self)


class CausalIntervention:
    """Runs edited forward passes for one model."""

    def __init__(self, model: CogniModel):
        self.model = model

    def positions(self, positions: Sequence[int] | None, length: int) -> list[int]:
        chosen = list(range(length)) if positions is None else [int(p) for p in positions]
        if not chosen or any(not -length <= p < length for p in chosen):
            raise ValueError(f"positions {chosen} are invalid for {length} tokens")
        return sorted({p % length for p in chosen})

    @torch.no_grad()
    def run(self, inputs: Any, answer: int, edits: dict[int, Edit] | None = None, *,
            positions: Sequence[int] | None = None, condition: str = "baseline",
            baseline_logits: torch.Tensor | None = None) -> tuple[Outcome, torch.Tensor]:
        """``edits`` maps a layer to a function of the ``[1, positions, hidden]`` residual slice.

        Returns the outcome and the final-position logits. Unselected positions are left bit-identical.
        """
        encoded = self.model.encode(inputs)
        if encoded["input_ids"].shape[0] != 1:
            raise ValueError("Interventions run one prompt at a time.")
        where = self.positions(positions, encoded["input_ids"].shape[1])
        edit_norm, residual_norm = {}, {}

        def wrap(layer: int, edit: Edit) -> Edit:
            def apply(hidden: torch.Tensor) -> torch.Tensor:
                before = hidden[:, where].float()
                after = edit(before)
                edit_norm[layer] = (after - before).norm(dim=-1).mean().item()
                residual_norm[layer] = before.norm(dim=-1).mean().item()
                hidden = hidden.clone()
                hidden[:, where] = after.to(hidden.dtype)
                return hidden
            return apply

        total = self.model.get_num_layers()
        wrapped = {resolve_layers(k, total)[0]: wrap(resolve_layers(k, total)[0], e) for k, e in (edits or {}).items()}
        with edit_residuals(self.model.get_layers(), wrapped):
            logits = self.model.model(**encoded, use_cache=False).logits[0, -1].float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"The {condition!r} condition produced non-finite logits.")
        log_probs = logits.log_softmax(-1)
        kl = None
        if baseline_logits is not None:
            base = baseline_logits.to(logits.device).log_softmax(-1)
            kl = max(0.0, (base.exp() * (base - log_probs)).sum().item())
        top = int(logits.argmax())
        return Outcome(condition, log_probs[answer].item(), top == answer, top, kl, edit_norm, residual_norm), logits

    @torch.no_grad()
    def residuals(self, inputs: Any, layers: Sequence[int]) -> dict[int, torch.Tensor]:
        with record_residuals(self.model.get_layers(), layers) as store:
            self.model.model(**self.model.encode(inputs), use_cache=False)
        return {k: v.float() for k, v in store.items()}
