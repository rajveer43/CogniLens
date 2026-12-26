"""What was run, on what, with which versions."""

from __future__ import annotations

import hashlib
import platform
import random
from importlib import metadata
from typing import Any

import numpy as np
import torch

from cognilens.models.base import CogniModel
from cognilens.version import __version__

_PACKAGES = ("torch", "transformers", "numpy", "scipy", "scikit-learn", "pydantic", "pandas", "safetensors",
             "bitsandbytes", "unsloth")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def environment() -> dict[str, Any]:
    cuda = torch.cuda.is_available()
    return {"cognilens": __version__, "python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor(), "cuda": torch.version.cuda if cuda else None,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda else [],
            "packages": {p: v for p in _PACKAGES if (v := _version(p))}}


def describe_model(model: CogniModel) -> dict[str, Any]:
    """Revisions are the resolved commits when the files came from the Hub, else ``None``."""
    config = getattr(model.model, "config", None)
    quantization = getattr(config, "quantization_config", None)
    if hasattr(quantization, "to_dict"):
        quantization = quantization.to_dict()
    tokenizer_kwargs = getattr(model.tokenizer, "init_kwargs", {})
    return {"name": model.name, "requested_revision": model.revision,
            "revision": getattr(config, "_commit_hash", None),
            "tokenizer_revision": tokenizer_kwargs.get("_commit_hash"),
            "backend": model.backend, "precision": str(model.dtype), "device": str(model.device),
            "quantization": str(quantization) if quantization else None, "architecture": model.spec.to_dict()}


def tensors_hash(tensors: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(tensors):
        digest.update(name.encode())
        digest.update(tensors[name].detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
