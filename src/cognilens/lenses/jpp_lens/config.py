from pydantic import Field

from cognilens.lenses.r_lens.config import RLensConfig


class JppLensConfig(RLensConfig):
    """Defaults are the released recipe (Ayonrinde & Lindsey, 2026)."""

    num_experts: int = Field(8, ge=1)
    projection_dim: int = Field(64, ge=1, description="PCA dimension in which activations are clustered.")
    kmeans_iterations: int = Field(100, ge=1)
    min_expert_positions: int = Field(50, ge=1, description="Smaller experts fall back to the pooled Jacobian.")
    pass_k: int = Field(10, ge=1)
    top_n: int = Field(3, ge=1)
    search_steps: int = Field(200, ge=0)
    learning_rate: float = Field(0.05, gt=0)
    temperature: float = Field(0.1, gt=0)
    exact_every: int = Field(5, ge=1)
    readout_filter: bool = True
