from typing import Literal

from pydantic import Field

from cognilens.lenses.base import LensConfig


class TemplateLensConfig(LensConfig):
    ridge: float = Field(1e-2, gt=0, description="Ridge term, as a fraction of the mean activation variance.")
    score: Literal["projection", "cosine"] = "projection"  # the paper projects; a public release uses cosine
    min_contexts: int = Field(2, ge=1)
