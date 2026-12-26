"""The reconstructor: phrase in, whitened activation that precedes the phrase out."""

from __future__ import annotations

import copy

import torch
from torch import nn

from cognilens.activations.hooks import record_residuals
from cognilens.models.base import CogniModel


def trainable_copy(model: CogniModel, last_blocks: int | None) -> CogniModel:
    """An fp32 copy of the subject model with all weights, or only its last blocks, trainable."""
    if getattr(model.model, "is_quantized", False) or getattr(model.model, "quantization_method", None):
        raise ValueError("The Oracle Lens fine-tunes copies of the model, so load it without quantization.")
    clone = CogniModel(copy.deepcopy(model.model).float(), model.tokenizer, name=model.name, backend=model.backend,
                       overrides={"layers": model.spec.layers_path, "final_norm": model.spec.final_norm_path,
                                  "unembedding": model.spec.unembedding_path})
    parts = [clone.model] if last_blocks is None else [*clone.get_layers()[-last_blocks:], clone.get_final_norm()]
    for part in parts:
        part.requires_grad_(True)
    return clone


class Reconstructor(nn.Module):
    """A fine-tuned model copy read at the phrase's last token through a linear head.

    The paper does not say where the prediction is read out; the last block plus an identity-initialised
    linear map is CogniLens's choice.
    """

    def __init__(self, subject: CogniModel, last_blocks: int | None):
        super().__init__()
        self.lm = trainable_copy(subject, last_blocks)
        self.body = self.lm.model
        self.head = nn.Linear(subject.get_hidden_size(), subject.get_hidden_size()).to(self.lm.device)
        nn.init.eye_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, phrases: list[tuple[int, ...]]) -> torch.Tensor:
        """Unit directions in whitened space, ``[len(phrases), hidden]``."""
        width = max(map(len, phrases))
        ids = torch.zeros(len(phrases), width, dtype=torch.long, device=self.lm.device)
        mask = torch.zeros_like(ids)
        for row, phrase in enumerate(phrases):  # right padding: causal attention never sees it
            ids[row, :len(phrase)] = torch.tensor(phrase, device=ids.device)
            mask[row, :len(phrase)] = 1
        last = self.lm.get_num_layers() - 1
        with record_residuals(self.lm.get_layers(), [last], detach=False) as store:
            self.body(input_ids=ids, attention_mask=mask, use_cache=False)
        rows = torch.arange(len(phrases), device=ids.device)
        return nn.functional.normalize(self.head(store[last][rows, mask.sum(1) - 1]), dim=-1)

    @torch.no_grad()
    def encode(self, phrases: list[tuple[int, ...]], batch_size: int = 64) -> torch.Tensor:
        return torch.cat([self(phrases[i:i + batch_size]) for i in range(0, len(phrases), batch_size)])
