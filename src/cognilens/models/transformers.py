"""Hugging Face Transformers backend."""

from __future__ import annotations

from typing import Any

from cognilens.models.base import CogniModel
from cognilens.models.vision import CogniVisionModel
from cognilens.utils.device import best_device, resolve_dtype


def _load_model(auto_class: str, name: str, *, device_map: Any = None, torch_dtype: Any = "auto",
                dtype: Any = None, load_in_4bit: bool = False, load_in_8bit: bool = False,
                revision: str | None = None, **kwargs) -> Any:
    import transformers

    if load_in_4bit or load_in_8bit:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as exc:
            raise ImportError('Quantized loading needs: pip install "cognilens[quantization]"') from exc
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=load_in_4bit, load_in_8bit=load_in_8bit)
        device_map = device_map or "auto"
    # transformers 5 renamed torch_dtype to dtype.
    key = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
    kwargs[key] = resolve_dtype(dtype if dtype is not None else torch_dtype)
    if device_map is not None:
        kwargs["device_map"] = device_map
    model = getattr(transformers, auto_class).from_pretrained(name, revision=revision, **kwargs)
    return model.to(best_device()) if device_map is None else model


def load_transformers(name: str, *, revision: str | None = None, overrides: dict[str, str] | None = None,
                      **kwargs) -> CogniModel:
    import transformers

    model = _load_model("AutoModelForCausalLM", name, revision=revision, **kwargs)
    tokenizer = transformers.AutoTokenizer.from_pretrained(name, revision=revision)
    return CogniModel(model, tokenizer, name=name, revision=revision, overrides=overrides)


def load_transformers_vision(name: str, *, revision: str | None = None, overrides: dict[str, str] | None = None,
                             **kwargs) -> CogniVisionModel:
    """A vision-language model with its processor."""
    import transformers

    model = _load_model("AutoModelForImageTextToText", name, revision=revision, **kwargs)
    processor = transformers.AutoProcessor.from_pretrained(name, revision=revision)
    return CogniVisionModel(model, processor, name=name, revision=revision, overrides=overrides)
