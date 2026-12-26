"""Layer-wise relevance propagation as detach edits to the forward graph (RelP, arXiv:2508.21258).

Forward values do not change; an ordinary backward pass then returns propagation coefficients.

* LN rule: in ``g * x / rms(x)`` the factor ``1 / rms(x)`` is a constant.
* Identity rule: in ``act(z) = z * gate(z)`` the gate is a constant.
* Half rule: the gated product ``act * up`` passes half its relevance to each factor.

Attention, including its q/k/v norms, keeps ordinary gradients, as in the published R-Lens. Every
patched module is run against its stock forward and rejected on any mismatch, and a norm or MLP with no
rule raises: a silent fallback would give a plain gradient labelled as relevance.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from torch import nn

from cognilens.models.base import CogniModel

_SKIP = {"self_attn", "attention", "attn", "vision_tower", "vision_model", "visual", "audio_tower"}


class UnsupportedRelevanceError(RuntimeError):
    """A module has no verified propagation rule."""


@dataclass
class RelevanceReport:
    ln_rule: list[str] = field(default_factory=list)
    mlp_rule: list[str] = field(default_factory=list)
    extensions: list[str] = field(default_factory=list)  # modules outside the published rule set


def _rms(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    eps = getattr(module, "variance_epsilon", getattr(module, "eps", None))
    x32 = x.float()
    return x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps).detach()


def _norm_forward(module: nn.Module) -> Callable:
    if isinstance(module, nn.LayerNorm):
        def forward(x):
            centred = x - x.mean(-1, keepdim=True)
            scale = torch.rsqrt(x.var(-1, unbiased=False, keepdim=True) + module.eps).detach()
            out = centred * scale
            out = out * module.weight if module.weight is not None else out
            return out + module.bias if module.bias is not None else out
    elif type(module).__name__.startswith(("Gemma2", "Gemma3", "Qwen3_5")):
        def forward(x):
            return (_rms(module, x) * (1.0 + module.weight.float())).type_as(x)
    elif type(module).__name__.startswith("Olmo"):
        def forward(x):
            return (module.weight * _rms(module, x)).to(x.dtype)
    else:
        def forward(x):
            return module.weight * _rms(module, x).to(x.dtype)
    return forward


def _gate(activation: Callable) -> Callable:
    """``gate`` with ``act(z) = z * gate(z)``, for SiLU and both GELU forms."""
    name = type(activation).__name__
    if name in ("SiLU", "SiLUActivation"):
        return torch.sigmoid
    if name in ("GELUTanh", "NewGELUActivation", "PytorchGELUTanh"):
        return lambda z: 0.5 * (1 + torch.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z.pow(3))))
    if name in ("GELUActivation", "GELU"):
        return lambda z: 0.5 * (1 + torch.erf(z / math.sqrt(2)))
    raise UnsupportedRelevanceError(f"No identity rule for activation {name}; SiLU and GELU are covered.")


def _activation_forward(activation: Callable, identity: bool) -> Callable:
    if not identity:
        return type(activation).forward.__get__(activation)
    gate = _gate(activation)
    return lambda z: z * gate(z).detach()


def _mlp_forward(module: nn.Module, identity: bool, half: bool) -> tuple[Callable, bool] | None:
    """``(patched forward, is_extension)`` for a gated MLP, or ``None`` if the module is not one."""
    def halve(p):
        return 0.5 * p + 0.5 * p.detach() if half else p

    if all(hasattr(module, a) for a in ("gate_proj", "up_proj", "down_proj", "act_fn")):
        act = _activation_forward(module.act_fn, identity)
        return lambda x: module.down_proj(halve(act(module.gate_proj(x)) * module.up_proj(x))), False
    if all(hasattr(module, a) for a in ("gate_up_proj", "down_proj", "activation_fn")):  # Phi-3
        act = _activation_forward(module.activation_fn, identity)

        def forward(x):
            gate, up = module.gate_up_proj(x).chunk(2, dim=-1)
            return module.down_proj(halve(up * act(gate)))
        return forward, True
    return None


def _check_same(module: nn.Module, patched: Callable, name: str, dim: int) -> None:
    """The patched forward must reproduce the stock one."""
    weight = next(module.parameters(), None)
    device, dtype = (weight.device, weight.dtype) if weight is not None else (torch.device("cpu"), torch.float32)
    if not dtype.is_floating_point:  # packed quantized weights
        dtype = torch.float32
    x = torch.randn(4, dim, generator=torch.Generator().manual_seed(0)).to(device, dtype)
    with torch.no_grad():
        stock, ours = module(x).float(), patched(x).float()
    tolerance = 1e-5 if dtype in (torch.float32, torch.float64) else 2e-2
    if not torch.allclose(stock, ours, rtol=tolerance, atol=tolerance * max(1.0, stock.abs().max().item())):
        raise UnsupportedRelevanceError(
            f"{type(module).__name__} at {name!r} does not match the form its relevance rule assumes.")


@contextmanager
def relevance_graph(model: CogniModel, *, ln_rule: bool = True, identity_rule: bool = True, half_rule: bool = True,
                    allow_extensions: bool = True) -> Iterator[RelevanceReport]:
    """While active, forward passes record a graph whose backward pass propagates relevance."""
    if any(getattr(m, "gradient_checkpointing", False) for m in model.model.modules()):
        raise UnsupportedRelevanceError("Disable gradient checkpointing: it re-runs forwards without the rules.")
    report, plan = RelevanceReport(), []
    for index, block in enumerate(model.get_layers()):
        for sub, module in block.named_modules():
            name = f"{model.spec.layers_path}.{index}.{sub}"
            if not _SKIP.isdisjoint(sub.split(".")):
                continue
            kind = type(module).__name__
            if isinstance(module, nn.LayerNorm) or kind.endswith("RMSNorm"):
                if ln_rule:
                    patched = _norm_forward(module)
                    _check_same(module, patched, name, module.weight.shape[0])
                    plan.append((module, patched))
                    report.ln_rule.append(name)
                    if isinstance(module, nn.LayerNorm):
                        report.extensions.append(name)
            elif kind.endswith("MLP") and (identity_rule or half_rule):
                gated = _mlp_forward(module, identity_rule, half_rule)
                if gated is not None:
                    patched, extension = gated
                    _check_same(module, patched, name, model.get_hidden_size())
                    plan.append((module, patched))
                else:  # act(W x): only the identity rule applies, there is no product to halve
                    activation = next((getattr(module, a) for a in ("act", "activation_fn", "act_fn")
                                       if hasattr(module, a)), None)
                    if not isinstance(activation, nn.Module):
                        raise UnsupportedRelevanceError(f"No relevance rule for {kind} at {name!r}.")
                    if identity_rule:
                        patched = _activation_forward(activation, True)
                        _check_same(activation, patched, name, 64)
                        plan.append((activation, patched))
                    extension = True
                report.mlp_rule.append(name)
                if extension:
                    report.extensions.append(name)
            elif "Moe" in kind or "Experts" in kind or "SparseMoe" in kind:
                raise UnsupportedRelevanceError(f"Mixture-of-experts module {kind} at {name!r} has no rule yet.")
    if ln_rule and not report.ln_rule:
        raise UnsupportedRelevanceError(f"No normalization to apply the LN rule to in {model.spec.block_class}.")
    if (identity_rule or half_rule) and not report.mlp_rule:
        raise UnsupportedRelevanceError(f"No MLP to apply relevance rules to in {model.spec.block_class}.")
    if report.extensions and not allow_extensions:
        raise UnsupportedRelevanceError(f"Outside the published rule set: {report.extensions[:3]} ...")
    previous = [(module, module.__dict__.get("forward")) for module, _ in plan]
    try:
        for module, patched in plan:
            object.__setattr__(module, "forward", patched)
        yield report
    finally:
        for module, original in reversed(previous):
            if original is None:
                module.__dict__.pop("forward", None)
            else:
                object.__setattr__(module, "forward", original)
