"""J++ Lens (Ayonrinde & Lindsey, 2026): filtered expert Jacobians through a relevance graph.

    J_l = sum_i w_{l,i} * mean over cluster i of the relevance Jacobian

Clusters exist only while fitting. At inference the lens is one matrix per layer, read over a
vocabulary without tokens that contain no letter or digit.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import torch
from tqdm.auto import tqdm

from cognilens.lenses.base import check_finite
from cognilens.lenses.j_lens.jacobian import RecordedGraph, estimate_cost, kept_positions
from cognilens.lenses.j_lens.lens import LinearMapLens
from cognilens.lenses.jpp_lens.config import JppLensConfig
from cognilens.lenses.jpp_lens.experts import Router, fit_router
from cognilens.lenses.jpp_lens.filtering import LabelledPrompt, non_semantic_ids, search_weights
from cognilens.lenses.r_lens.lens import rule_options
from cognilens.lenses.r_lens.relevance import relevance_graph

log = logging.getLogger(__name__)


class JppLens(LinearMapLens):
    name = "jpp"
    config_class = JppLensConfig

    def __init__(self, model, config=None):
        super().__init__(model, config)
        self.experts: dict[int, torch.Tensor] = {}  # layer -> [experts, hidden, hidden]
        self.weights: dict[int, torch.Tensor] = {}
        self.routers: dict[int, Router] = {}

    def fit(self, prompts: Sequence[Any], labelled: Sequence[LabelledPrompt], layers: Any = None,
            progress: bool = False) -> JppLens:
        """Fit experts on ``prompts`` and their weights on ``labelled``.

        Evaluate on other labelled prompts: the weights are chosen to do well on these.
        """
        if self.config.mode != "exact":
            raise ValueError("J++ needs per-position gradients to build experts, so only mode='exact' works.")
        if not labelled:
            raise ValueError("J++ learns its expert weights from labelled prompts; pass at least one.")
        chosen, target = self.resolve_fit_layers(layers)
        corpus, digest = self.encode_corpus(prompts)
        with relevance_graph(self.model, **rule_options(self.config)) as report:
            pass
        self.routers = self._fit_routers(corpus, chosen)
        sums, counts = self._fit_experts(corpus, chosen, target, progress)
        info = self.base_fit_info(corpus, digest, target)
        info |= {"num_experts": self.config.num_experts, "num_labelled_prompts": len(labelled),
                 "approximation": "none",
                 "cost": estimate_cost(self.model, len(chosen) * (self.config.num_experts + 1), len(corpus),
                                       self.config.rows_per_pass),
                 "published_rules_only": not report.extensions, "layers": {}}

        spare = {t for p in labelled for c in p.candidates for t in c}
        self._set_filter(spare)
        info["readout_filter"] = self.excluded_ids is not None
        info["excluded_tokens"] = 0 if self.excluded_ids is None else len(self.excluded_ids)
        finals = {layer: [] for layer in chosen}
        for prompt in labelled:
            cache = self.model.forward_with_cache(prompt.inputs, chosen)
            for layer in chosen:
                finals[layer].append(cache[layer][0, -1].float())

        experts, weights, jacobians = {}, {}, {}
        for layer in chosen:
            check_finite(sums[layer], f"J++ expert sums at layer {layer}")
            pooled = sums[layer].sum(0) / counts[layer].sum()
            small = counts[layer] < self.config.min_expert_positions
            means = sums[layer] / counts[layer].clamp(min=1)[:, None, None]
            means[small] = pooled
            if small.any():
                log.warning("J++ layer %d: experts %s saw fewer than %d positions and use the pooled Jacobian",
                            layer, small.nonzero()[:, 0].tolist(), self.config.min_expert_positions)
            hidden = torch.stack(finals[layer])
            transports = torch.einsum("eij,pj->pei", means.to(hidden.device), hidden)
            excluded = None if self.excluded_ids is None else self.excluded_ids.to(hidden.device)
            found = search_weights(transports, list(labelled), self.model.unembed, excluded, self.config)
            experts[layer], weights[layer] = means, found.weights
            jacobians[layer] = torch.einsum("e,eij->ij", found.weights, means)
            info["layers"][str(layer)] = {
                "positions_per_expert": counts[layer].int().tolist(), "pooled_fallback": small.tolist(),
                "weights": found.weights.tolist(), "fitting_recall_at_k": found.recall,
                "search_start": found.start, "search_step": found.step}
        self.experts, self.weights, self.jacobians, self.fit_info = experts, weights, jacobians, info
        return self

    def _set_filter(self, spare: set[int]) -> None:
        self.excluded_ids = None
        if self.config.readout_filter and self.model.tokenizer is not None:
            ids = non_semantic_ids(self.model.tokenizer, self.model.spec.vocab_size, spare)
            self.excluded_ids = torch.tensor(ids, dtype=torch.long) if ids else None

    def _fit_routers(self, corpus, layers) -> dict[int, Router]:
        points = {layer: [] for layer in layers}
        for ids in corpus:
            cache = self.model.forward_with_cache(ids, layers)
            keep = kept_positions(ids.shape[1], self.config.skip_first)
            for layer in layers:
                points[layer].append(cache[layer][0].float().cpu()[keep])
        c = self.config
        return {layer: fit_router(torch.cat(p), c.num_experts, c.projection_dim, c.kmeans_iterations, c.seed)
                for layer, p in points.items()}

    def _fit_experts(self, corpus, layers, target, progress):
        dim, k = self.model.get_hidden_size(), self.config.num_experts
        sums = {layer: torch.zeros(k, dim, dim) for layer in layers}
        counts = {layer: torch.zeros(k) for layer in layers}
        for ids in tqdm(corpus, disable=not progress, desc="jpp experts"):
            graph = RecordedGraph(self.model, ids, layers, target, self.config.skip_first,
                                  self.config.rows_per_pass, relevance_graph(self.model, **rule_options(self.config)))
            member = {}
            for layer, source in zip(layers, graph.sources, strict=True):
                owner = self.routers[layer].assign(source[0, graph.positions.to(source.device)].detach())
                member[layer] = torch.nn.functional.one_hot(owner, k).float()  # [positions, experts]
                counts[layer] += member[layer].sum(0)
            for start, grads in graph.rows():
                for layer, grad in zip(layers, grads, strict=True):
                    part = torch.einsum("pe,bpn->ebn", member[layer].to(grad.device), grad)
                    sums[layer][:, start:start + grad.shape[0]] += part.cpu()
        return sums, counts

    def pooled_jacobian(self, layer: int) -> torch.Tensor:
        """The position-weighted R-Lens map from the same fit: the like-for-like baseline for the filter."""
        self.require_layer(layer)
        counts = torch.tensor(self.fit_info["layers"][str(layer)]["positions_per_expert"], dtype=torch.float32)
        small = torch.tensor(self.fit_info["layers"][str(layer)]["pooled_fallback"])
        if small.any():  # fallback experts already hold the pooled map
            return self.experts[layer][small][0]
        return torch.einsum("e,eij->ij", counts / counts.sum(), self.experts[layer])

    def state(self) -> dict[str, torch.Tensor]:
        out = super().state()
        for layer in self.fitted_layers:
            router = self.routers[layer]
            out |= {f"experts.{layer}": self.experts[layer], f"weights.{layer}": self.weights[layer],
                    f"router.{layer}.mean": router.mean, f"router.{layer}.components": router.components,
                    f"router.{layer}.centroids": router.centroids}
        if self.excluded_ids is not None:
            out["excluded_ids"] = self.excluded_ids
        return out

    def load_state(self, tensors: dict[str, torch.Tensor]) -> None:
        super().load_state(tensors)
        self.experts = {layer: tensors[f"experts.{layer}"] for layer in self.jacobians}
        self.weights = {layer: tensors[f"weights.{layer}"] for layer in self.jacobians}
        self.routers = {layer: Router(*(tensors[f"router.{layer}.{part}"] for part in
                                        ("mean", "components", "centroids"))) for layer in self.jacobians}
        self.excluded_ids = tensors.get("excluded_ids")
