"""Ablate a direction, then put its clean value back at a later layer."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from cognilens.interventions.ablation import ablate
from cognilens.interventions.activation_patching import patch
from cognilens.interventions.base import CausalIntervention, Outcome


def recovery_ratio(baseline: float, ablated: float, restored: float, minimum: float = 0.05) -> float | None:
    """``(restored - ablated) / (baseline - ablated)``; ``None`` if the ablation did too little to recover from."""
    damage = baseline - ablated
    return None if abs(damage) < minimum else (restored - ablated) / damage


def restoration_experiment(engine: CausalIntervention, inputs: Any, answer: int, directions: torch.Tensor,
                           layer: int, restore_layer: int, *, positions: Sequence[int] | None = None,
                           source: Any = None) -> dict[str, Outcome]:
    """Baseline, ablated, restored and, with an equal-length ``source`` prompt, patched.

    Restoration rewrites only the ablated directions, at ``restore_layer > layer``. Replacing the whole
    residual there at every position would recover the output by construction and show nothing.
    """
    if restore_layer <= layer:
        raise ValueError("restore_layer must come after the ablated layer.")
    encoded = engine.model.encode(inputs)
    where = engine.positions(positions, encoded["input_ids"].shape[1])
    baseline, logits = engine.run(encoded, answer)
    options = {"positions": where, "baseline_logits": logits}
    clean = engine.residuals(encoded, [restore_layer])[restore_layer][:, where]
    out = {"baseline": baseline,
           "ablated": engine.run(encoded, answer, {layer: ablate(directions)}, condition="ablated", **options)[0],
           "restored": engine.run(encoded, answer, {layer: ablate(directions),
                                                    restore_layer: patch(clean, directions)},
                                  condition="restored", **options)[0]}
    if source is not None:
        other = engine.residuals(source, [layer])[layer]
        if other.shape[1] != encoded["input_ids"].shape[1]:
            raise ValueError("The source prompt must have the same number of tokens as the target.")
        out["patched"] = engine.run(encoded, answer, {layer: patch(other[:, where])}, condition="patched",
                                    **options)[0]
    return out
