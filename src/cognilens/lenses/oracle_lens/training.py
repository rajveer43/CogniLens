"""Sparse non-negative decomposition and the four training stages."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from scipy.optimize import nnls
from tqdm.auto import tqdm


def refit(directions: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Non-negative least squares for one activation, and the fraction of its squared norm explained.

    Whitened activations are centred on the corpus mean, so this is the explained whitened variance.
    """
    a, b = directions.detach().cpu().double().numpy(), target.detach().cpu().double().numpy()
    coefficients, residual = nnls(a.T, b)
    return torch.from_numpy(coefficients).float(), float(1 - residual**2 / max(float(b @ b), 1e-12))


def matching_pursuit(dictionary: torch.Tensor, target: torch.Tensor, steps: int, allowed: torch.Tensor):
    """Non-negative orthogonal matching pursuit over unit rows: ``(selection order, coefficients, explained)``."""
    chosen: list[int] = []
    coefficients, explained = torch.zeros(0), 0.0
    residual, open_rows = target.clone(), allowed.clone()
    for _ in range(min(steps, int(allowed.sum()))):
        scores = (dictionary @ residual).masked_fill(~open_rows, float("-inf"))
        best = int(scores.argmax())
        if scores[best] <= 1e-6:
            break
        chosen.append(best)
        open_rows[best] = False
        coefficients, explained = refit(dictionary[chosen], target)
        residual = target - coefficients.to(target) @ dictionary[chosen]
    return chosen, coefficients, explained


def sample_spans(corpus: Sequence[torch.Tensor], count: int, lengths: Sequence[int], rng: np.random.Generator,
                 every_length: bool = False) -> list[tuple[int, int, tuple[int, ...]]]:
    """``(document, position, next tokens)``: the phrase is what follows ``position``."""
    spans, usable = [], [i for i, ids in enumerate(corpus) if ids.shape[1] > min(lengths) + 1]
    if not usable:
        raise ValueError(f"No document is longer than {min(lengths) + 1} tokens.")
    while len(spans) < count:
        doc = int(rng.choice(usable))
        ids = corpus[doc][0].tolist()
        fits = [n for n in lengths if n < len(ids) - 1]
        for n in fits if every_length else [int(rng.choice(fits))]:
            start = int(rng.integers(0, len(ids) - n))
            spans.append((doc, start, tuple(ids[start + 1:start + 1 + n])))
    return spans


def _step(optimizer, loss, parameters) -> float:
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, 1.0)
    optimizer.step()
    return loss.item()


def _trainable(module) -> list[torch.nn.Parameter]:
    return [p for p in module.parameters() if p.requires_grad]


def train_reconstructor(reconstructor, corpus, whitened, config, rng, progress=False) -> list[float]:
    """Stage 1: cosine error between the prediction and the whitened preceding activation."""
    parameters = _trainable(reconstructor)
    optimizer, losses = torch.optim.AdamW(parameters, lr=config.learning_rate), []
    lengths = range(1, config.max_phrase_length + 1)
    for _ in tqdm(range(config.reconstructor_steps), disable=not progress, desc="reconstructor"):
        spans = sample_spans(corpus, config.batch_size, lengths, rng)
        target = torch.nn.functional.normalize(torch.stack([whitened[d][p] for d, p, _ in spans]), dim=-1)
        predicted = reconstructor([phrase for *_, phrase in spans])
        losses.append(_step(optimizer, (1 - (predicted * target.to(predicted)).sum(-1)).mean(), parameters))
    return losses


def build_dictionary(corpus, reconstructor, config, rng) -> dict[int, tuple[list[tuple[int, ...]], torch.Tensor]]:
    """Stage 2: deduplicated corpus phrases of each length with their reconstructed directions."""
    spans = sample_spans(corpus, config.dictionary_positions, config.dictionary_lengths, rng, every_length=True)
    out = {}
    for n in config.dictionary_lengths:
        phrases = sorted({phrase for *_, phrase in spans if len(phrase) == n})
        if len(phrases) >= 2:
            out[n] = (phrases, reconstructor.encode(phrases))
    if not out:
        raise ValueError("The corpus is too small to build a phrase dictionary.")
    return out


def train_oracle(oracle, activations, dictionary, config, rng, progress=False) -> list[float]:
    """Stages 3 and 4: imitate the teacher's phrase lists, one phrase length per batch."""
    parameters = _trainable(oracle)
    optimizer, losses, lengths = torch.optim.AdamW(parameters, lr=config.learning_rate), [], sorted(dictionary)
    for _ in tqdm(range(config.oracle_steps), disable=not progress, desc="oracle"):
        length = int(rng.choice(lengths))
        phrases, directions = dictionary[length]
        batch = activations[torch.from_numpy(rng.integers(0, len(activations), config.batch_size))].to(directions)
        kept, targets = [], []
        for row, target in enumerate(batch):
            # A random half per example, so the oracle cannot memorise one ranking of the dictionary.
            allowed = torch.zeros(len(phrases), dtype=torch.bool, device=directions.device)
            allowed[torch.from_numpy(rng.permutation(len(phrases))[:max(1, len(phrases) // 2)])] = True
            chosen, *_ = matching_pursuit(directions, target, config.teacher_phrases, allowed)
            if chosen:
                kept.append(row)
                targets.append([phrases[i] for i in chosen[:config.num_phrases]])
        for count in sorted({len(t) for t in targets}):  # the prompt states K, so group by it
            rows = [i for i, t in enumerate(targets) if len(t) == count]
            total, tokens = oracle.log_prob(batch[[kept[i] for i in rows]],
                                            [oracle.join(targets[i]) for i in rows], count, length)
            losses.append(_step(optimizer, -(total.sum() / tokens.sum()), parameters))
    return losses


def reward(oracle, reconstructor, tokens, target, count, length, penalty) -> float:
    phrases = [p[:reconstructor.lm.spec.vocab_size] for p in oracle.split(tokens)]
    if not phrases:
        return -penalty * count
    explained = refit(reconstructor.encode(phrases), target)[1]
    miscount = abs(len(phrases) - count) / count
    mislength = float(np.mean([abs(len(p) - length) / length for p in phrases]))
    return explained - penalty * (miscount + mislength)


def reinforce(oracle, reconstructor, activations, config, rng, generator, progress=False) -> list[float]:
    """Policy-gradient refinement on explained whitened variance, with a running-mean baseline.

    The paper names the reward but not the algorithm; REINFORCE is CogniLens's choice.
    """
    parameters = _trainable(oracle)
    optimizer, rewards, baseline = torch.optim.AdamW(parameters, lr=config.rl_learning_rate), [], None
    for _ in tqdm(range(config.rl_steps), disable=not progress, desc="oracle RL"):
        length = int(rng.choice(config.dictionary_lengths))
        batch = activations[torch.from_numpy(rng.integers(0, len(activations), config.batch_size))]
        batch = batch.to(oracle.lm.device)
        tokens = oracle.sample(batch, config.num_phrases, length, config.temperature, generator)
        scores = torch.tensor([reward(oracle, reconstructor, t, a, config.num_phrases, length, config.format_penalty)
                               for t, a in zip(tokens, batch, strict=True)])
        baseline = scores.mean() if baseline is None else 0.9 * baseline + 0.1 * scores.mean()
        log_prob, _ = oracle.log_prob(batch, tokens, config.num_phrases, length)
        _step(optimizer, -((scores - baseline).to(log_prob) * log_prob).mean(), parameters)
        rewards.append(scores.mean().item())
    return rewards


def summary(values: list[Any]) -> dict[str, float] | None:
    """First- and last-tenth means, enough to see whether a stage learned anything."""
    if not values:
        return None
    n = max(1, len(values) // 10)
    return {"first": float(np.mean(values[:n])), "last": float(np.mean(values[-n:])), "steps": len(values)}
