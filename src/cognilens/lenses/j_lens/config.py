from typing import Literal

from pydantic import Field

from cognilens.lenses.base import LensConfig


class JLensConfig(LensConfig):
    """Defaults follow the reference implementation; ``target_layer=-2`` is the paper's penultimate variant."""

    target_layer: int = -1
    skip_first: int = Field(16, ge=0, description="Early positions left out: attention sinks.")
    max_length: int = Field(128, ge=2)
    rows_per_pass: int = Field(8, ge=1, description="Jacobian rows per backward pass; lower it to save memory.")
    mode: Literal["exact", "low_rank"] = "exact"
    rank: int = Field(64, ge=1, description="Used only by mode='low_rank', a CogniLens extension.")
    seed: int = 0
