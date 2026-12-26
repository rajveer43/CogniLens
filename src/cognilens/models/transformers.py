"""Hugging Face Transformers backend."""

from __future__ import annotations

from typing import Any

from cognilens.models.base import CogniModel
from cognilens.utils.device import best_device, resolve_dtype


def load_transformers(name: str, *, device_map: Any = None, torch_dtype: Any = "auto", dtype: Any = None,
                      load_in_4bit: bool = False, load_in_8bit: bool = False, revision: str | None = None,
                      overrides: dict[str, str] | None = None, **kwargs) -> CogniModel:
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
    model = transformers.AutoModelForCausalLM.from_pretrained(name, revision=revision, **kwargs)
    if device_map is None:
        model = model.to(best_device())
    tokenizer = transformers.AutoTokenizer.from_pretrained(name, revision=revision)
    return CogniModel(model, tokenizer, name=name, revision=revision, overrides=overrides)
