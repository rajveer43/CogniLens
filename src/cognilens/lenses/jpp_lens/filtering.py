"""Jacobian Filtering (learned signed expert weights) and Readout Filtering."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class LabelledPrompt:
    """A prompt whose last token should reveal known intermediates.

    ``candidates`` has one entry per intermediate: the token ids that count as naming it. ``group``
    is the task it belongs to; the objective averages over groups.
    """

    inputs: Any
    candidates: tuple[tuple[int, ...], ...]
    group: str = "default"

    @classmethod
    def from_concepts(cls, tokenizer: Any, prompt: str, concepts: list[str], group: str = "default") -> LabelledPrompt:
        """Use every single-token spelling of each concept (leading space, capitalised)."""
        candidates = []
        for concept in concepts:
            forms = {space + word for word in (concept, concept.capitalize()) for space in ("", " ")}
            encoded = [tokenizer.encode(form, add_special_tokens=False) for form in sorted(forms)]
            ids = tuple(sorted({e[0] for e in encoded if len(e) == 1}))
            if not ids:
                raise ValueError(f"{concept!r} is not a single token for this model, so J++ cannot be fitted on it.")
            candidates.append(ids)
        return cls(prompt, tuple(candidates), group)


@dataclass(frozen=True)
class SearchResult:
    weights: torch.Tensor  # unit L2; may be negative
    recall: float  # exact recall@k on the fitting prompts, so optimistic
    start: str
    step: int


def non_semantic_ids(tokenizer: Any, vocab_size: int, spare: set[int]) -> list[int]:
    """Tokens with no letter or digit, except any that a labelled intermediate needs."""
    return [i for i in range(vocab_size)
            if i not in spare and not any(c.isalnum() for c in tokenizer.decode([i]))]


def _margins(logits, item, candidates, excluded, k):
    """Best candidate logit minus the k-th largest: non-negative exactly when the rank is at most k."""
    spread = logits.std(1).detach()[item]
    if excluded is not None:
        logits = logits.index_fill(1, excluded, float("-inf"))
    rows = logits[item]
    return rows.gather(1, candidates).amax(1) - rows.topk(k, 1).values[:, -1], spread


def _group_mean(values, group, count):
    return torch.stack([values[group == g].mean() for g in range(count)]).mean()


def search_weights(transports: torch.Tensor, prompts: list[LabelledPrompt], unembed: Callable,
                   excluded: torch.Tensor | None, config: Any) -> SearchResult:
    """Fit one layer's expert weights. ``transports`` is ``[prompts, experts, hidden]``.

    Adam ascends a sigmoid surrogate of recall@k from three starts (uniform, best single expert, top-n
    experts); the iterate with the best exact recall wins. The reference caches expert logits, which is
    exact only for an RMSNorm head; here each candidate map goes through the model's real unembedding,
    which gives the same objective for RMSNorm models and stays correct for the others.
    """
    experts, names = transports.shape[1], sorted({p.group for p in prompts})
    pairs = [(i, list(c), names.index(p.group)) for i, p in enumerate(prompts) for c in p.candidates]
    if not pairs or not all(c for _, c, _ in pairs):
        raise ValueError("Every labelled prompt needs at least one intermediate with at least one token id.")
    width = max(len(c) for _, c, _ in pairs)
    dev = transports.device
    item = torch.tensor([p[0] for p in pairs], device=dev)
    candidates = torch.tensor([c + c[:1] * (width - len(c)) for _, c, _ in pairs], device=dev)
    group = torch.tensor([p[2] for p in pairs], device=dev)

    def score(weights):
        mapped = torch.einsum("e,ped->pd", weights, transports)
        # Undo the final norm's scaling. Ranks do not change, but the spread below is detached, so the
        # surrogate's gradient does: without this factor the search departs from the published one.
        logits = unembed(mapped).float().to(dev) * mapped.pow(2).mean(-1, keepdim=True).sqrt()
        margin, spread = _margins(logits, item, candidates, excluded, min(config.pass_k, logits.shape[1]))
        exact = _group_mean((margin >= 0).float(), group, len(names)).item()
        return exact, _group_mean(torch.sigmoid(margin / (config.temperature * spread)), group, len(names))

    with torch.no_grad():
        alone = [score(row)[0] for row in torch.eye(experts, device=dev)]
    order = sorted(range(experts), key=lambda e: (-alone[e], e))
    starts = {"uniform": range(experts), "best_expert": order[:1], "top_experts": order[:config.top_n]}
    best: tuple[float, float, SearchResult] | None = None
    for name, members in starts.items():
        raw = torch.zeros(experts, device=dev)
        raw[list(members)] = 1.0
        raw = (raw / raw.norm()).requires_grad_(True)
        optimizer = torch.optim.Adam([raw], lr=config.learning_rate)
        for step in range(config.search_steps + 1):
            unit = raw / raw.norm()
            exact, smooth = score(unit)
            if step % config.exact_every == 0 or step == config.search_steps:
                key = (exact, smooth.item())
                if best is None or key > best[:2]:
                    best = (*key, SearchResult(unit.detach().cpu().clone(), exact, name, step))
            if step < config.search_steps:
                optimizer.zero_grad()
                (-smooth).backward()
                optimizer.step()
    return best[2]
