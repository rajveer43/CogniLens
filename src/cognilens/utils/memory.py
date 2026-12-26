"""Memory estimates, so an expensive run can be sized before it starts."""

from __future__ import annotations

import torch


def available_bytes(device: torch.device) -> int | None:
    """Free memory on ``device``, or ``None`` where PyTorch cannot tell (CPU)."""
    if device.type == "cuda":
        return torch.cuda.mem_get_info(device)[0]
    if device.type == "mps":
        return torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
    return None


def activation_bytes(tokens: int, layers: int, hidden: int, dtype: torch.dtype) -> int:
    return tokens * layers * hidden * dtype.itemsize


def batch_size_for(tokens_per_item: int, layers: int, hidden: int, dtype: torch.dtype, budget: int,
                   maximum: int = 256) -> int:
    """Largest batch whose *captured activations* fit ``budget`` bytes. The forward pass needs more."""
    return max(1, min(maximum, budget // max(1, activation_bytes(tokens_per_item, layers, hidden, dtype))))
