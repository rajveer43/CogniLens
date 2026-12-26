"""Forward hooks on decoder blocks. Layer ``l`` always means the residual stream *after* block ``l``."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager

import torch
from torch import nn


def block_hidden(output: object) -> torch.Tensor:
    """The hidden state of a block output, which is a tensor or a tuple starting with one."""
    hidden = output[0] if isinstance(output, (tuple, list)) else output
    if not isinstance(hidden, torch.Tensor):
        raise TypeError(f"Decoder block returned {type(output).__name__}, expected a tensor or tuple.")
    return hidden


def replace_hidden(output: object, hidden: torch.Tensor) -> object:
    if isinstance(output, (tuple, list)):
        return type(output)([hidden, *output[1:]])
    return hidden


def resolve_layers(layers: str | int | Iterable[int] | None, num_layers: int) -> list[int]:
    """Sorted unique layer indices. ``None``/``"all"`` is every layer; negatives count from the end."""
    if layers is None or layers == "all":
        return list(range(num_layers))
    if isinstance(layers, str):
        raise ValueError(f"layers must be 'all', an int or a list of ints, got {layers!r}")
    requested = [layers] if isinstance(layers, int) else list(layers)
    bad = [i for i in requested if not -num_layers <= i < num_layers]
    if bad or not requested:
        raise ValueError(f"Layers {bad or requested} are invalid for a model with {num_layers} layers.")
    return sorted({i % num_layers for i in requested})


@contextmanager
def record_residuals(blocks: Sequence[nn.Module], layers: Iterable[int], *, detach: bool = True):
    """Yield a dict that is filled with ``{layer: [batch, seq, hidden]}`` by the next forward pass."""
    store: dict[int, torch.Tensor] = {}
    handles = []

    def make(layer: int):
        def hook(_module, _args, output):
            hidden = block_hidden(output)
            store[layer] = hidden.detach() if detach else hidden
        return hook

    try:
        for layer in layers:
            handles.append(blocks[layer].register_forward_hook(make(layer)))
        yield store
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def edit_residuals(blocks: Sequence[nn.Module], edits: dict[int, Callable[[torch.Tensor], torch.Tensor]]):
    """Replace the residual after each block in ``edits`` with ``edit(hidden)``."""
    handles = []

    def make(edit):
        return lambda _module, _args, output: replace_hidden(output, edit(block_hidden(output)))

    try:
        for layer, edit in edits.items():
            handles.append(blocks[layer].register_forward_hook(make(edit)))
        yield
    finally:
        for handle in handles:
            handle.remove()
