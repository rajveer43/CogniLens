"""Logit Lens: ``softmax(W_U norm(h_l))``. The J-Lens with ``J_l = I``."""

from __future__ import annotations

import torch

from cognilens.lenses.base import VocabularyLens
from cognilens.lenses.logit.config import LogitLensConfig


class LogitLens(VocabularyLens):
    name = "logit"
    requires_fitting = False
    config_class = LogitLensConfig

    @property
    def fitted_layers(self) -> list[int]:
        return list(range(self.model.get_num_layers()))

    def transport(self, hidden: torch.Tensor, layer: int) -> torch.Tensor:
        return hidden

    def directions(self, ids: list[int], layer: int) -> torch.Tensor:
        self.require_layer(layer)
        return self.head_rows(ids)
