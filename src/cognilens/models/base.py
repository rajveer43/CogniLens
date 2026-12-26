"""The model adapter every other part of CogniLens talks to."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from torch import nn

from cognilens.activations.cache import ActivationCache
from cognilens.activations.hooks import record_residuals, resolve_layers
from cognilens.models.architecture import ArchitectureSpec, discover_architecture, get_path


class CogniModel:
    """A causal language model plus its discovered architecture."""

    def __init__(self, model: nn.Module, tokenizer: Any = None, *, name: str | None = None,
                 backend: str = "transformers", revision: str | None = None,
                 overrides: dict[str, str] | None = None):
        self.model = model.eval()
        self.model.requires_grad_(False)
        self.tokenizer = tokenizer
        self.name = name or getattr(getattr(model, "config", None), "_name_or_path", "") or type(model).__name__
        self.backend = backend
        self.revision = revision
        self.spec: ArchitectureSpec = discover_architecture(model, overrides)

    @classmethod
    def from_pretrained(cls, name: str, backend: str = "transformers", **kwargs) -> CogniModel:
        from cognilens.models.registry import get_backend

        return get_backend(backend)(name, **kwargs)

    # --- structure -------------------------------------------------------------------------
    def get_layers(self) -> nn.ModuleList:
        return get_path(self.model, self.spec.layers_path)

    def get_num_layers(self) -> int:
        return self.spec.num_layers

    def get_hidden_size(self) -> int:
        return self.spec.hidden_size

    def get_tokenizer(self) -> Any:
        if self.tokenizer is None:
            raise ValueError("This CogniModel has no tokenizer; pass one, or pass token ids instead of text.")
        return self.tokenizer

    def get_embeddings(self) -> nn.Module:
        return self.model.get_input_embeddings()

    def get_unembedding(self) -> nn.Module:
        return get_path(self.model, self.spec.unembedding_path)

    def get_final_norm(self) -> nn.Module:
        return get_path(self.model, self.spec.final_norm_path)

    def get_residual_stream(self, layer: int) -> nn.Module:
        """The block whose output is the residual stream at ``layer``."""
        return self.get_layers()[resolve_layers(layer, self.spec.num_layers)[0]]

    @property
    def device(self) -> torch.device:
        return self.get_embeddings().weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.get_final_norm().weight.dtype

    # --- computation -----------------------------------------------------------------------
    def unembed(self, hidden: torch.Tensor) -> torch.Tensor:
        """Final norm, vocabulary head and any logit scaling, exactly as the model applies them."""
        norm = self.get_final_norm()
        hidden = hidden.to(device=norm.weight.device, dtype=norm.weight.dtype)
        logits = self.get_unembedding()(norm(hidden)) * self.spec.logit_multiplier
        cap = self.spec.final_logit_softcap
        return torch.tanh(logits / cap) * cap if cap else logits

    def encode(self, inputs: Any, max_length: int | None = None) -> dict[str, torch.Tensor]:
        """Token ids and mask from text, a list of texts, an id tensor or a tokenizer output."""
        if isinstance(inputs, str):
            inputs = [inputs]
        if isinstance(inputs, (list, tuple)) and inputs and isinstance(inputs[0], str):
            tokenizer = self.get_tokenizer()
            if tokenizer.pad_token is None and len(inputs) > 1:
                tokenizer.pad_token = tokenizer.eos_token
            inputs = tokenizer(list(inputs), return_tensors="pt", padding=len(inputs) > 1,
                               truncation=max_length is not None, max_length=max_length)
        if isinstance(inputs, torch.Tensor):
            inputs = {"input_ids": inputs if inputs.ndim == 2 else inputs[None]}
        if "input_ids" not in inputs or inputs["input_ids"].shape[-1] == 0:
            raise ValueError("Inputs must contain at least one token.")
        ids = inputs["input_ids"].to(self.device)
        mask = inputs.get("attention_mask")
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids) if mask is None else mask.to(self.device)}

    def forward(self, inputs: Any) -> torch.Tensor:
        return self.model(**self.encode(inputs), use_cache=False).logits

    @torch.no_grad()
    def forward_with_cache(self, inputs: Any, layers: str | int | Iterable[int] = "all",
                           offload: bool = False) -> ActivationCache:
        encoded = self.encode(inputs)
        wanted = resolve_layers(layers, self.spec.num_layers)
        with record_residuals(self.get_layers(), wanted) as store:
            logits = self.model(**encoded, use_cache=False).logits
        residuals = {k: v.cpu() if offload else v for k, v in store.items()}
        meta = {"model": self.name, "backend": self.backend, "dtype": str(self.dtype)}
        return ActivationCache(residuals, encoded["input_ids"], encoded["attention_mask"], logits, meta)

    def capture_activations(self, inputs: Any, layers: str | int | Iterable[int] = "all",
                            offload: bool = True) -> ActivationCache:
        cache = self.forward_with_cache(inputs, layers, offload)
        cache.logits = None
        return cache

    @torch.no_grad()
    def verify(self, inputs: Any = None, atol: float = 1e-3) -> float:
        """Check that ``unembed(last residual)`` reproduces the model's logits; return the max error.

        This catches a wrong norm, a missed logit scaling or an unusual head on a new architecture.
        """
        if inputs is None:
            inputs = torch.arange(1, min(9, self.spec.vocab_size))[None]
        cache = self.forward_with_cache(inputs, layers=-1)
        error = (self.unembed(cache[self.spec.num_layers - 1]).float() - cache.logits.float()).abs().max().item()
        scale = max(1.0, cache.logits.float().abs().max().item())
        if not error <= atol * scale:
            raise RuntimeError(
                f"{self.spec.model_class}: unembedding the last residual differs from the model's logits by "
                f"{error:.3g}. The discovered final norm or head is wrong for this model, so lens readouts "
                "would be too."
            )
        return error
