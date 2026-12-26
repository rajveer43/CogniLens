"""Estimating averaged residual-to-residual Jacobians without building per-position Jacobians.

For one prompt with kept positions K, the published estimator is

    J_l = mean_{s in K} sum_{t in K, t >= s} d h_target[t] / d h_l[s].

A one-hot cotangent at output dimension i, placed at every kept position at once, gives row i for
every source position in a single backward pass.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import nullcontext

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from cognilens.activations.hooks import block_hidden, replace_hidden
from cognilens.models.base import CogniModel


def kept_positions(length: int, skip_first: int) -> torch.Tensor:
    """Every position except the first ``skip_first`` and the last."""
    kept = torch.arange(skip_first, length - 1)
    if not len(kept):
        raise ValueError(f"A prompt of {length} tokens is too short: skip_first={skip_first} leaves no position.")
    return kept


class RecordedGraph:
    """One forward pass whose autograd graph starts at the earliest source layer."""

    def __init__(self, model: CogniModel, input_ids: torch.Tensor, layers: list[int], target: int,
                 skip_first: int, copies: int = 1, surgery=None, double_backward: bool = False):
        if max(layers) >= target:
            raise ValueError(f"Source layers {layers} must all come before the target layer {target}.")
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Jacobians are estimated one unpadded prompt at a time.")
        self.layers, self.positions = layers, kept_positions(input_ids.shape[1], skip_first).to(model.device)
        first, residuals, handles = min(layers), {}, []

        def make(layer: int):
            def hook(_module, _args, output):
                hidden = block_hidden(output)
                if layer == first:
                    hidden = hidden.detach().requires_grad_(True)
                residuals[layer] = hidden
                return replace_hidden(output, hidden)
            return hook

        blocks = model.get_layers()
        # Fused attention kernels have no double-backward formula; the maths kernel does.
        kernel = sdpa_kernel(SDPBackend.MATH) if double_backward else nullcontext()
        try:
            for layer in {*layers, target}:
                handles.append(blocks[layer].register_forward_hook(make(layer)))
            with torch.enable_grad(), kernel, surgery or nullcontext():
                model.model(input_ids=input_ids.expand(copies, -1), use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        self.sources = [residuals[layer] for layer in layers]
        self.target = residuals[target]

    def rows(self) -> Iterator[tuple[int, list[torch.Tensor]]]:
        """Yield ``(first_row, [per layer: [rows, kept positions, hidden]])`` until all rows are done."""
        copies, _, dim = self.target.shape
        for start in range(0, dim, copies):
            count = min(copies, dim - start)
            cotangent = torch.zeros_like(self.target)
            batch = torch.arange(count, device=cotangent.device)[:, None]
            cotangent[batch, self.positions[None], start + batch] = 1.0
            grads = torch.autograd.grad(self.target, self.sources, cotangent, retain_graph=start + count < dim)
            yield start, [g[:count, self.positions.to(g.device)].float() for g in grads]

    def vjp(self, vectors: torch.Tensor) -> list[torch.Tensor]:
        """``vectors @ J_l`` for ``[copies, hidden]`` vectors, without forming ``J_l``."""
        cotangent = torch.zeros_like(self.target)
        cotangent[:, self.positions] = vectors.to(cotangent)[:, None]
        grads = torch.autograd.grad(self.target, self.sources, cotangent, retain_graph=True)
        return [g[:, self.positions.to(g.device)].float().mean(1) for g in grads]

    def jvp(self, index: int, vectors: torch.Tensor) -> torch.Tensor:
        """``J_l @ v`` for each of ``[copies, hidden]`` vectors at source ``index`` (double-backward trick)."""
        source = self.sources[index]
        dummy = torch.zeros_like(self.target, requires_grad=True)
        grad, = torch.autograd.grad(self.target, source, dummy, retain_graph=True, create_graph=True)
        tangent = torch.zeros_like(source)
        tangent[:, self.positions.to(source.device)] = vectors.to(source)[:, None]
        out, = torch.autograd.grad(grad, dummy, tangent, retain_graph=True)
        return out[:, self.positions].float().sum(1) / len(self.positions)


def prompt_jacobian(graph: RecordedGraph) -> list[torch.Tensor]:
    dim = graph.target.shape[-1]
    out = [torch.zeros(dim, dim) for _ in graph.layers]
    for start, grads in graph.rows():
        for jacobian, grad in zip(out, grads, strict=True):
            jacobian[start:start + grad.shape[0]] = grad.mean(1).cpu()
    return out


def estimate_cost(model: CogniModel, num_layers: int, prompts: int, rows_per_pass: int) -> dict[str, float]:
    """What an exact fit will need, so it can be checked before starting."""
    dim = model.get_hidden_size()
    return {"backward_passes": prompts * math.ceil(dim / rows_per_pass),
            "jacobian_cpu_gib": num_layers * dim * dim * 4 / 2**30}
