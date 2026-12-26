"""J-Lens (Gurnee et al., 2026): ``softmax(W_U norm(J_l h_l))`` with a corpus-averaged Jacobian."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from typing import Any

import torch
from tqdm.auto import tqdm

from cognilens.activations.hooks import resolve_layers
from cognilens.lenses.base import VocabularyLens, check_finite
from cognilens.lenses.j_lens.config import JLensConfig
from cognilens.lenses.j_lens.jacobian import RecordedGraph, estimate_cost, prompt_jacobian

log = logging.getLogger(__name__)


class LinearMapLens(VocabularyLens):
    """Storage and readout for lenses that end up as one matrix per layer (J, R and J++)."""

    def __init__(self, model, config=None):
        super().__init__(model, config)
        self.jacobians: dict[int, torch.Tensor] = {}

    @property
    def fitted_layers(self) -> list[int]:
        return sorted(self.jacobians)

    def transport(self, hidden: torch.Tensor, layer: int) -> torch.Tensor:
        self.require_layer(layer)
        return hidden.float() @ self.jacobians[layer].to(hidden.device).T

    def directions(self, ids: list[int], layer: int) -> torch.Tensor:
        self.require_layer(layer)
        return self.head_rows(ids) @ self.jacobians[layer]

    def state(self) -> dict[str, torch.Tensor]:
        return {f"jacobian.{k}": v for k, v in self.jacobians.items()}

    def load_state(self, tensors: dict[str, torch.Tensor]) -> None:
        self.jacobians = {int(k.split(".")[1]): v for k, v in tensors.items() if k.startswith("jacobian.")}

    def resolve_fit_layers(self, layers: Any) -> tuple[list[int], int]:
        """Source layers (all before the target by default) and the target layer."""
        total = self.model.get_num_layers()
        target = resolve_layers(self.config.target_layer, total)[0]
        chosen = list(range(target)) if layers in (None, "all") else resolve_layers(layers, total)
        if not chosen or max(chosen) >= target:
            raise ValueError(f"Fit layers must come before the target layer {target}; got {chosen}.")
        return chosen, target

    def encode_corpus(self, prompts: Sequence[Any]) -> tuple[list[torch.Tensor], str]:
        """Token ids for prompts long enough to use, and a hash identifying the calibration corpus."""
        kept, skipped, digest = [], 0, hashlib.sha256()
        minimum = self.config.skip_first + 2
        for prompt in prompts:
            ids = self.model.encode(prompt, max_length=self.config.max_length)["input_ids"][:, :self.config.max_length]
            if ids.shape[1] < minimum:
                skipped += 1
                continue
            kept.append(ids)
            digest.update(str(ids.tolist()).encode())
        if skipped:
            log.warning("%s: skipped %d prompts shorter than %d tokens", self.name, skipped, minimum)
        if not kept:
            raise ValueError(f"No calibration prompt has at least skip_first + 2 = {minimum} tokens.")
        return kept, digest.hexdigest()

    def base_fit_info(self, corpus: list[torch.Tensor], digest: str, target: int) -> dict[str, Any]:
        return {"num_prompts": len(corpus), "corpus_sha256": digest, "target_layer": target,
                "model_dtype": str(self.model.dtype), "accumulation_dtype": "torch.float32"}


class JLens(LinearMapLens):
    name = "j"
    config_class = JLensConfig

    def surgery(self):
        """Context manager active while the forward graph is recorded. The J-Lens uses plain gradients."""
        return None

    def fit(self, prompts: Sequence[Any], layers: Any = None, progress: bool = False) -> JLens:
        chosen, target = self.resolve_fit_layers(layers)
        corpus, digest = self.encode_corpus(prompts)
        info = self.base_fit_info(corpus, digest, target)
        if self.config.mode == "exact":
            info["cost"] = estimate_cost(self.model, len(chosen), len(corpus), self.config.rows_per_pass)
            log.info("%s fit: %s", self.name, info["cost"])
            sums = [0.0] * len(chosen)
            for ids in tqdm(corpus, disable=not progress, desc=f"{self.name} lens"):
                graph = self._graph(ids, chosen, target, self.config.rows_per_pass)
                sums = [s + j for s, j in zip(sums, prompt_jacobian(graph), strict=True)]
            result = [s / len(corpus) for s in sums]
            info["approximation"] = "none"
        else:
            result = self._fit_low_rank(corpus, chosen, target, progress)
            info["approximation"] = f"randomized rank {min(self.config.rank, self.model.get_hidden_size())}"
        self.jacobians = {layer: check_finite(j, f"{self.name} Jacobian at layer {layer}")
                          for layer, j in zip(chosen, result, strict=True)}
        self.fit_info = info
        return self

    def _graph(self, ids, layers, target, copies, double_backward=False) -> RecordedGraph:
        return RecordedGraph(self.model, ids, layers, target, self.config.skip_first, copies,
                             self.surgery(), double_backward)

    def _fit_low_rank(self, corpus, layers, target, progress) -> list[torch.Tensor]:
        """``J ~ (J Q) Q^T`` where ``Q`` spans random combinations of the rows of the averaged ``J``.

        VJPs find the row space and JVPs project onto it, so ``rank`` passes of each replace ``hidden``
        backward passes. This is a CogniLens extension, not part of the published method.
        """
        dim, copies = self.model.get_hidden_size(), self.config.rows_per_pass
        rank = min(self.config.rank, dim)
        probes = torch.randn(rank, dim, generator=torch.Generator().manual_seed(self.config.seed))
        padded = (rank + copies - 1) // copies * copies
        probes = torch.cat([probes, torch.zeros(padded - rank, dim)])
        sketches = [torch.zeros(padded, dim) for _ in layers]
        for ids in tqdm(corpus, disable=not progress, desc=f"{self.name} lens sketch"):
            graph = self._graph(ids, layers, target, copies)
            for i in range(0, padded, copies):
                for sketch, part in zip(sketches, graph.vjp(probes[i:i + copies]), strict=True):
                    sketch[i:i + copies] += part.cpu() / len(corpus)
        bases = [torch.linalg.qr(s[:rank].T).Q for s in sketches]  # [hidden, rank]
        images = [torch.zeros(padded, dim) for _ in layers]
        for ids in tqdm(corpus, disable=not progress, desc=f"{self.name} lens projection"):
            graph = self._graph(ids, layers, target, copies, double_backward=True)
            for index, basis in enumerate(bases):
                vectors = torch.cat([basis.T, torch.zeros(padded - rank, dim)])
                for i in range(0, padded, copies):
                    images[index][i:i + copies] += graph.jvp(index, vectors[i:i + copies]).cpu() / len(corpus)
        return [image[:rank].T @ basis.T for image, basis in zip(images, bases, strict=True)]
