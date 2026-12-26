"""The oracle: a second model copy that writes a phrase list for an injected activation."""

from __future__ import annotations

import inspect

import torch
from torch import nn

from cognilens.lenses.oracle_lens.reconstructor import trainable_copy
from cognilens.models.base import CogniModel

Phrases = list[tuple[int, ...]]


class Oracle(nn.Module):
    """Prompt ``[activation] K phrases of N tokens:`` followed by phrases, each closed by a separator.

    The whitened activation replaces one input embedding, scaled to the typical embedding norm. The paper
    injects into the residual stream without naming a layer; the input is CogniLens's choice.
    """

    def __init__(self, subject: CogniModel, last_blocks: int | None):
        super().__init__()
        self.lm = trainable_copy(subject, last_blocks)
        self.body = self.lm.model
        eos = getattr(subject.model.config, "eos_token_id", None)
        self.separator = int((eos[0] if isinstance(eos, (list, tuple)) else eos) or 0)
        # transformers is renaming past_key_values to cache; use whichever this model declares.
        accepted = inspect.signature(type(self.body).forward).parameters
        self.cache_argument = "past_key_values" if "past_key_values" in accepted else "cache"
        weight = self.lm.get_embeddings().weight.detach()
        self.scale = weight.norm(dim=-1).median().item()

    def prompt_ids(self, count: int, length: int) -> list[int]:
        tokenizer = self.lm.tokenizer
        if tokenizer is None:  # token-only models: the two numbers themselves
            vocab = self.lm.spec.vocab_size
            return [count % vocab, length % vocab]
        return tokenizer.encode(f"{count} phrases of {length} tokens:", add_special_tokens=False)

    def _embed(self, activations: torch.Tensor, count: int, length: int, target: torch.Tensor | None = None):
        embed = self.lm.get_embeddings()
        prompt = torch.tensor(self.prompt_ids(count, length), device=self.lm.device)
        parts = [nn.functional.normalize(activations.float(), dim=-1)[:, None].to(self.lm.device) * self.scale,
                 embed(prompt)[None].expand(len(activations), -1, -1)]
        if target is not None:
            parts.append(embed(target))
        return torch.cat(parts, 1), 1 + len(prompt)

    def log_prob(self, activations: torch.Tensor, targets: list[list[int]], count: int, length: int):
        """Summed log-probability of each target token list, and the token counts."""
        width = max(map(len, targets))
        ids = torch.full((len(targets), width), self.separator, device=self.lm.device)
        mask = torch.zeros(len(targets), width, device=self.lm.device)
        for row, target in enumerate(targets):
            ids[row, :len(target)] = torch.tensor(target, device=ids.device)
            mask[row, :len(target)] = 1
        embedded, start = self._embed(activations, count, length, ids)
        logits = self.body(inputs_embeds=embedded, use_cache=False).logits[:, start - 1:-1].float()
        chosen = logits.log_softmax(-1).gather(-1, ids[..., None])[..., 0]
        return (chosen * mask).sum(1), mask.sum(1)

    def join(self, phrases: Phrases) -> list[int]:
        return [t for phrase in phrases for t in (*phrase, self.separator)]

    def split(self, tokens: list[int]) -> Phrases:
        phrases, current = [], []
        for token in tokens:
            if token != self.separator:
                current.append(token)
            elif current:
                phrases.append(tuple(current))
                current = []
        return phrases + ([tuple(current)] if current else [])

    @torch.no_grad()
    def sample(self, activations: torch.Tensor, count: int, length: int, temperature: float,
               generator: torch.Generator) -> list[list[int]]:
        """Token lists, stopped after ``count`` separators or ``count * (length + 1)`` tokens."""
        embedded, _ = self._embed(activations, count, length)
        out = self.body(inputs_embeds=embedded, use_cache=True)
        tokens: list[list[int]] = [[] for _ in range(len(activations))]
        for step in range(count * (length + 1)):
            probs = (out.logits[:, -1].float() / temperature).softmax(-1).cpu()
            drawn = torch.multinomial(probs, 1, generator=generator)
            for row, token in enumerate(drawn[:, 0].tolist()):
                if tokens[row].count(self.separator) < count:
                    tokens[row].append(token)
            done = all(t.count(self.separator) >= count for t in tokens)
            if done or step == count * (length + 1) - 1:
                break
            out = self.body(input_ids=drawn.to(self.lm.device), use_cache=True,
                            **{self.cache_argument: out.past_key_values})
        return tokens
