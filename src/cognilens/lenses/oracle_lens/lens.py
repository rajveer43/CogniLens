"""Oracle Lens (Gurnee et al., 2026, appendix): free-form phrases that sparsely rebuild an activation."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from cognilens.activations.hooks import resolve_layers
from cognilens.lenses.base import Lens, Readout, check_finite
from cognilens.lenses.oracle_lens.config import OracleLensConfig
from cognilens.lenses.oracle_lens.oracle import Oracle
from cognilens.lenses.oracle_lens.reconstructor import Reconstructor
from cognilens.lenses.oracle_lens.training import (
    build_dictionary,
    refit,
    reinforce,
    summary,
    train_oracle,
    train_reconstructor,
)
from cognilens.lenses.template_lens.whitening import Moments, inverse_sqrt

log = logging.getLogger(__name__)


class OracleLens(Lens):
    name = "oracle"
    config_class = OracleLensConfig

    def __init__(self, model, config: OracleLensConfig | None = None):
        super().__init__(model, config or OracleLensConfig(layer=model.get_num_layers() * 2 // 3))
        self.reconstructor: Reconstructor | None = None
        self.oracle: Oracle | None = None
        self.mean: torch.Tensor | None = None
        self.whitener: torch.Tensor | None = None  # (Sigma + lambda I)^(-1/2)

    @property
    def layer(self) -> int:
        return resolve_layers(self.config.layer, self.model.get_num_layers())[0]

    @property
    def fitted_layers(self) -> list[int]:
        return [self.layer] if self.oracle is not None else []

    def whiten(self, hidden: torch.Tensor) -> torch.Tensor:
        return (hidden.float() - self.mean.to(hidden.device)) @ self.whitener.to(hidden.device)

    def _build(self) -> None:
        blocks = None if self.config.mode == "full" else self.config.trainable_blocks
        self.reconstructor, self.oracle = Reconstructor(self.model, blocks), Oracle(self.model, blocks)

    def fit(self, corpus: Sequence[Any], progress: bool = False) -> OracleLens:
        """Fit on at least four documents, split into disjoint parts for the reconstructor, the dictionary,
        the oracle and held-out evaluation."""
        docs = [self.model.encode(doc)["input_ids"] for doc in corpus]
        if len(docs) < 4:
            raise ValueError("The Oracle Lens needs at least 4 documents, so its stages use disjoint data.")
        config, rng = self.config, np.random.default_rng(self.config.seed)
        generator = torch.Generator().manual_seed(config.seed)
        parts = [[docs[i] for i in part] for part in np.array_split(rng.permutation(len(docs)), 4)]
        moments, raw = Moments(self.model.get_hidden_size()), []
        for i, part in enumerate(parts):
            raw.append([self.model.capture_activations(ids, [self.layer])[self.layer][0].float() for ids in part])
            if i < 3:  # the held-out part takes no part in the whitening
                for points in raw[-1]:
                    moments.update(points[1:])
        self.mean = moments.mean.float()
        self.whitener = check_finite(inverse_sqrt(moments.regularized(config.ridge)).float(), "whitening matrix")
        white = [[self.whiten(points) for points in part] for part in raw]

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self._build()
        reconstructor, oracle = self.reconstructor, self.oracle
        self.reconstructor = self.oracle = None  # not usable until every stage has finished
        losses = train_reconstructor(reconstructor, parts[0], white[0], config, rng, progress)
        reconstructor.requires_grad_(False)
        dictionary = build_dictionary(parts[1], reconstructor, config, rng)
        activations = torch.cat([points[1:] for points in white[2]])
        imitation = train_oracle(oracle, activations, dictionary, config, rng, progress)
        full = config.mode == "full"
        rewards = reinforce(oracle, reconstructor, activations, config, rng, generator, progress) if full else []
        oracle.requires_grad_(False)
        self.reconstructor, self.oracle = reconstructor, oracle
        self.fit_info = {
            "mode": config.mode,
            "follows_published_stages": full and config.rl_steps > 0,
            "dictionary_sizes": {str(n): len(p) for n, (p, _) in dictionary.items()},
            "reconstructor_loss": summary(losses), "oracle_loss": summary(imitation), "rl_reward": summary(rewards),
            "num_documents": len(docs), "model_dtype": str(self.model.dtype), "training_dtype": "torch.float32"}
        held_out = torch.cat([points[1:] for points in raw[3]])
        scores = self.evaluate(held_out[:64])
        self.fit_info["held_out"] = scores
        self.fit_info["beats_shuffled_control"] = scores["explained_variance"] > scores["shuffled_control"]
        if not self.fit_info["beats_shuffled_control"]:
            log.warning("oracle lens: held-out phrases explain no more of their own activation (%.4f) than of another "
                        "one (%.4f). Its readouts are not informative; train longer on more text.",
                        scores["explained_variance"], scores["shuffled_control"])
        return self

    @torch.no_grad()
    def decode(self, activations: torch.Tensor, num_phrases: int | None = None, length: int = 4, seed: int = 0):
        """For each ``[n, hidden]`` activation: phrases, their coefficients and the explained variance."""
        self.require_layer(self.layer)
        count, targets = num_phrases or self.config.num_phrases, self.whiten(activations)
        sampled = self.oracle.sample(targets, count, length, self.config.temperature,
                                     torch.Generator().manual_seed(seed))
        out = []
        for tokens, target in zip(sampled, targets, strict=True):
            phrases = list(dict.fromkeys(self.oracle.split(tokens)))[:count]
            if not phrases:
                out.append(([], torch.zeros(0), 0.0))
                continue
            coefficients, explained = refit(self.reconstructor.encode(phrases), target)
            order = coefficients.argsort(descending=True)
            out.append(([phrases[i] for i in order.tolist()], coefficients[order], explained))
        return out

    def evaluate(self, activations: torch.Tensor, length: int | None = None) -> dict[str, float]:
        """Explained whitened variance, against a control that keeps the phrases but shuffles activations.

        The control shows how much any ``K`` directions explain. A lens no better than it has read nothing
        specific to the activation.
        """
        length = length or min(self.config.dictionary_lengths, key=lambda n: abs(n - 4))
        decoded, targets = self.decode(activations, length=length), self.whiten(activations)
        real, control = [], []
        for i, (phrases, _, explained) in enumerate(decoded):
            real.append(explained)
            other = targets[(i + 1) % len(targets)]
            control.append(refit(self.reconstructor.encode(phrases), other)[1] if phrases else 0.0)
        return {"explained_variance": float(np.mean(real)), "shuffled_control": float(np.mean(control)),
                "num_activations": len(real), "phrase_length": length}

    def _text(self, phrase: tuple[int, ...]) -> str:
        tokenizer = self.model.tokenizer
        return tokenizer.decode(list(phrase)) if tokenizer is not None else " ".join(map(str, phrase))

    def read(self, hidden: torch.Tensor, layer: int, top_k: int = 10, length: int = 4) -> Readout:
        """Unused slots have index -1, score NaN and an empty label; they are not zeros."""
        self.require_layer(layer)
        batch, positions, dim = hidden.shape
        decoded = self.decode(hidden.reshape(-1, dim), top_k, length)
        scores = torch.full((len(decoded), top_k), float("nan"))
        indices, labels = torch.full((len(decoded), top_k), -1), []
        for row, (phrases, coefficients, _) in enumerate(decoded):
            scores[row, :len(phrases)] = coefficients
            indices[row, :len(phrases)] = torch.arange(len(phrases))
            labels.append([self._text(p) for p in phrases] + [""] * (top_k - len(phrases)))
        explained = torch.tensor([d[2] for d in decoded]).reshape(batch, positions).tolist()
        shaped = [labels[i * positions:(i + 1) * positions] for i in range(batch)]
        return Readout(self.name, layer, shaped, indices.reshape(batch, positions, -1),
                       scores.reshape(batch, positions, -1), "nnls_coefficient",
                       extra={"explained_variance": explained, "mode": self.config.mode,
                              "beats_shuffled_control": self.fit_info["beats_shuffled_control"]})

    def phrase_directions(self, phrases: list[tuple[int, ...]]) -> torch.Tensor:
        """Template-style directions ``(Sigma + lambda I)^(-1/2) r(phrase)`` for token-id phrases."""
        self.require_layer(self.layer)
        return self.reconstructor.encode(phrases).cpu() @ self.whitener

    def directions(self, ids: list[int], layer: int) -> torch.Tensor:
        """Directions for single-token phrases; use :meth:`phrase_directions` for longer ones."""
        self.require_layer(layer)
        return self.phrase_directions([(i,) for i in ids])

    def concept_direction(self, concept: str, layer: int) -> torch.Tensor | None:
        self.require_layer(layer)
        ids = self.model.get_tokenizer().encode(" " + concept.strip(), add_special_tokens=False)
        return self.phrase_directions([tuple(ids)])[0]

    def state(self) -> dict[str, torch.Tensor]:
        out = {"mean": self.mean, "whitener": self.whitener}
        for part, module in (("reconstructor", self.reconstructor), ("oracle", self.oracle)):
            out |= {f"{part}.{k}": v for k, v in module.state_dict().items()}
        return out

    def load_state(self, tensors: dict[str, torch.Tensor]) -> None:
        self.mean, self.whitener = tensors["mean"], tensors["whitener"]
        self._build()
        for part, module in (("reconstructor", self.reconstructor), ("oracle", self.oracle)):
            module.load_state_dict({k[len(part) + 1:]: v for k, v in tensors.items() if k.startswith(part + ".")})
            module.requires_grad_(False)
