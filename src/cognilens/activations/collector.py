"""Chunked activation collection, optionally cached on disk."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from cognilens.activations.cache import ActivationCache


def collect_activations(model: Any, texts: Sequence[str], layers: Any = "all", batch_size: int = 1,
                        cache_dir: str | Path | None = None) -> Iterator[ActivationCache]:
    """Yield one CPU cache per batch. With ``cache_dir``, batches already on disk are loaded, not recomputed."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start:start + batch_size])
        if cache_dir is None:
            yield model.capture_activations(batch, layers)
            continue
        identity = [model.name, model.revision, str(model.dtype), repr(layers), batch]
        path = Path(cache_dir) / f"{hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]}.safetensors"
        if path.exists():
            yield ActivationCache.load(path)
            continue
        cache = model.capture_activations(batch, layers)
        temporary = path.with_suffix(".tmp")
        cache.save(temporary)
        temporary.replace(path)
        yield cache
