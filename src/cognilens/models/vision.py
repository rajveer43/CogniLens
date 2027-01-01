"""Vision-language models: a vision encoder whose output is fed into a decoder.

The decoder is handled by :class:`CogniModel` unchanged, so decoder lenses work on inputs that
contain images. This adapter adds the vision encoder's blocks.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Mapping
from typing import Any

import torch
from torch import nn

from cognilens.activations.hooks import record_residuals, resolve_layers
from cognilens.models.architecture import UnsupportedArchitectureError, get_path
from cognilens.models.base import CogniModel

_VISION_NAMES = {"visual", "vision_tower", "vision_model"}
_BLOCK_LIST_NAMES = {"blocks", "layers", "layer"}
_PREFIX_PARAMETERS = {"class_embedding", "cls_token", "class_token", "register_tokens"}


def _find_vision_layers(model: nn.Module) -> str | None:
    candidates = [
        (len(module), name) for name, module in model.named_modules()
        if isinstance(module, nn.ModuleList) and len(module) and name.split(".")[-1] in _BLOCK_LIST_NAMES
        and _VISION_NAMES.intersection(name.split("."))
    ]
    return max(candidates)[1] if candidates else None


def _count_prefix_tokens(model: nn.Module, layers_path: str) -> int:
    """Class and register tokens at the start of the encoder sequence, which are not patches."""
    parts = layers_path.split(".")
    end = next((i + 1 for i, part in enumerate(parts) if part in _VISION_NAMES), len(parts))
    tower = get_path(model, ".".join(parts[:end]))
    return sum(1 if parameter.ndim == 1 else parameter.shape[-2]
               for name, parameter in tower.named_parameters() if name.split(".")[-1] in _PREFIX_PARAMETERS)


class CogniVisionModel(CogniModel):
    """A vision-language model and its processor.

    Multimodal inputs are either the processor's output (a mapping with ``input_ids`` and
    ``pixel_values``) or ``{"image": ..., "question": ..., "answer": ...}``, which needs a processor
    with a chat template. ``overrides`` also takes ``vision_layers``, a module path.
    """

    def __init__(self, model: nn.Module, processor: Any = None, *, tokenizer: Any = None,
                 name: str | None = None, backend: str = "transformers-vision", revision: str | None = None,
                 overrides: dict[str, str] | None = None, prefix_tokens: int | None = None):
        overrides = dict(overrides or {})
        layers_path = overrides.pop("vision_layers", None)
        super().__init__(model, tokenizer or getattr(processor, "tokenizer", None), name=name, backend=backend,
                         revision=revision, overrides=overrides)
        self.processor = processor
        layers_path = layers_path or _find_vision_layers(model)
        layers = get_path(model, layers_path) if layers_path else None
        config = getattr(model, "config", None)
        image_token = getattr(config, "image_token_id", None)
        if image_token is None:
            image_token = getattr(config, "image_token_index", None)
        width = getattr(getattr(config, "vision_config", None), "hidden_size", None)
        missing = [what for what, absent in (
            ("a list of vision encoder blocks", not isinstance(layers, nn.ModuleList)),
            ("an image token id in the config", image_token is None),
            ("vision_config.hidden_size in the config", width is None),
        ) if absent]
        if missing:
            raise UnsupportedArchitectureError(type(model).__name__, missing)
        self.vision_layers_path = layers_path
        self.image_token_id = int(image_token)
        self.vision_hidden_size = int(width)
        self.prefix_tokens = _count_prefix_tokens(model, layers_path) if prefix_tokens is None else prefix_tokens

    @classmethod
    def from_pretrained(cls, name: str, backend: str = "transformers-vision", **kwargs) -> CogniVisionModel:
        return super().from_pretrained(name, backend, **kwargs)

    # --- structure -------------------------------------------------------------------------
    def get_vision_layers(self) -> nn.ModuleList:
        return get_path(self.model, self.vision_layers_path)

    def get_num_vision_layers(self) -> int:
        return len(self.get_vision_layers())

    def get_vision_hidden_size(self) -> int:
        return self.vision_hidden_size

    # --- inputs ----------------------------------------------------------------------------
    def process(self, image: Any, question: str = "", answer: str = "") -> Mapping:
        """Apply the processor's chat template to one image, its question and, if given, the answer."""
        if self.processor is None or not getattr(self.processor, "chat_template", None):
            raise ValueError("Building inputs from an image needs a processor with a chat template. Pass the "
                             "processor's output (a mapping with input_ids and pixel_values) instead.")
        content = [{"type": "image", "image": image}]
        if question:
            content.append({"type": "text", "text": question})
        messages = [{"role": "user", "content": content}]
        if answer:
            messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
        return self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=not answer,
                                                  return_dict=True, return_tensors="pt")

    def encode(self, inputs: Any, max_length: int | None = None) -> dict[str, torch.Tensor]:
        """As :meth:`CogniModel.encode`, and multimodal mappings. ``max_length`` applies to text only."""
        if not (isinstance(inputs, Mapping) and ("image" in inputs or "pixel_values" in inputs)):
            return super().encode(inputs, max_length)
        if "image" in inputs:
            inputs = self.process(**inputs)
        out = {k: v.to(self.device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        if "input_ids" not in out or "pixel_values" not in out:
            raise ValueError("Multimodal inputs need both input_ids and pixel_values.")
        dtype = next(self.get_vision_layers().parameters()).dtype
        if dtype.is_floating_point and out["pixel_values"].is_floating_point():
            out["pixel_values"] = out["pixel_values"].to(dtype)
        out.setdefault("attention_mask", torch.ones_like(out["input_ids"]))
        return out

    # --- computation -----------------------------------------------------------------------
    def forward_inputs(self, encoded: dict[str, torch.Tensor]) -> None:
        """One forward pass for its hooks, computing as few logits as the model allows."""
        options = {"use_cache": False}
        if "logits_to_keep" in inspect.signature(self.model.forward).parameters:
            options["logits_to_keep"] = 1
        self.model(**encoded, **options)

    def patch_states(self, hidden: torch.Tensor) -> torch.Tensor:
        """A vision block output as ``[row, patch, hidden]``, without class and register tokens.

        A row is what the encoder processes as one sequence in its batch: an image, or a tile for models
        that cut images into tiles. Encoders that join all images into one sequence (Qwen-VL) give one row.
        """
        return (hidden[None] if hidden.ndim == 2 else hidden)[:, self.prefix_tokens:]

    @torch.no_grad()
    def capture_vision(self, inputs: Any, layers: str | int | Iterable[int] = "all",
                       offload: bool = True) -> dict[int, torch.Tensor]:
        """``{vision layer: [row, patch, hidden]}`` after each requested encoder block."""
        encoded = self.encode(inputs)
        if "pixel_values" not in encoded:
            raise ValueError("capture_vision needs inputs with an image.")
        wanted = resolve_layers(layers, self.get_num_vision_layers())
        with record_residuals(self.get_vision_layers(), wanted) as store:
            self.forward_inputs(encoded)
        states = {k: self.patch_states(v) for k, v in store.items()}
        return {k: v.cpu() for k, v in states.items()} if offload else states
