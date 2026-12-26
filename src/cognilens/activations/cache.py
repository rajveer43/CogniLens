"""Typed container for residual activations, with safetensors persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


@dataclass
class ActivationCache:
    residuals: dict[int, torch.Tensor]  # layer -> [batch, seq, hidden], after that block
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    logits: torch.Tensor | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def layers(self) -> list[int]:
        return sorted(self.residuals)

    def __getitem__(self, layer: int) -> torch.Tensor:
        if layer not in self.residuals:
            raise KeyError(f"Layer {layer} was not captured; captured layers: {self.layers}")
        return self.residuals[layer]

    def save(self, path: str | Path) -> None:
        tensors = {f"residual.{k}": v for k, v in self.residuals.items()}
        tensors |= {"input_ids": self.input_ids, "attention_mask": self.attention_mask}
        if self.logits is not None:
            tensors["logits"] = self.logits
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tensors = {k: v.detach().cpu().contiguous().clone() for k, v in tensors.items()}
        save_file(tensors, str(path), metadata={"cognilens": json.dumps(self.metadata)})

    @classmethod
    def load(cls, path: str | Path) -> ActivationCache:
        with safe_open(str(path), framework="pt") as f:
            tensors = {k: f.get_tensor(k) for k in f.keys()}
            metadata = json.loads((f.metadata() or {}).get("cognilens", "{}"))
        residuals = {int(k.split(".")[1]): v for k, v in tensors.items() if k.startswith("residual.")}
        return cls(residuals, tensors["input_ids"], tensors["attention_mask"], tensors.get("logits"), metadata)
