"""Optional Unsloth backend. Unsloth is imported only when this loader is called."""

from __future__ import annotations

from cognilens.models.base import CogniModel
from cognilens.utils.device import resolve_dtype


def load_unsloth(name: str, *, load_in_4bit: bool = True, max_seq_length: int = 2048, torch_dtype=None,
                 revision: str | None = None, overrides: dict[str, str] | None = None, **kwargs) -> CogniModel:
    try:
        from unsloth import FastLanguageModel
    except ImportError as exc:
        raise ImportError('The unsloth backend needs: pip install "cognilens[unsloth]"') from exc
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=name, load_in_4bit=load_in_4bit, max_seq_length=max_seq_length,
        dtype=resolve_dtype(torch_dtype), revision=revision, **kwargs)
    return CogniModel(model, tokenizer, name=name, backend="unsloth", revision=revision, overrides=overrides)
