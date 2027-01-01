"""Named model-loading backends. Third parties add their own with :func:`register_backend`."""

from __future__ import annotations

from collections.abc import Callable

from cognilens.models.transformers import load_transformers, load_transformers_vision
from cognilens.models.unsloth import load_unsloth

_BACKENDS: dict[str, Callable] = {"transformers": load_transformers,
                                  "transformers-vision": load_transformers_vision, "unsloth": load_unsloth}


def register_backend(name: str, loader: Callable) -> None:
    if name in _BACKENDS:
        raise ValueError(f"Backend {name!r} is already registered.")
    _BACKENDS[name] = loader


def get_backend(name: str) -> Callable:
    if name not in _BACKENDS:
        raise ValueError(f"Unknown backend {name!r}; available: {sorted(_BACKENDS)}")
    return _BACKENDS[name]
