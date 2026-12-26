"""Template Lens (Gurnee et al., 2026, appendix): one whitened direction per phrase.

    t_w = (Sigma + lambda I)^-1 (mu_w - mu)

``mu_w`` is the mean residual at the end of passages for which phrase ``w`` is the natural next text.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import torch

from cognilens.activations.hooks import resolve_layers
from cognilens.lenses.base import Lens, Readout, check_finite
from cognilens.lenses.template_lens.config import TemplateLensConfig
from cognilens.lenses.template_lens.vocabulary import TemplateVocabulary
from cognilens.lenses.template_lens.whitening import Moments

log = logging.getLogger(__name__)


class TemplateLens(Lens):
    name = "template"
    config_class = TemplateLensConfig

    def __init__(self, model, config=None):
        super().__init__(model, config)
        self.phrases: list[str] = []
        self.categories: list[str] = []
        self.templates: dict[int, torch.Tensor] = {}  # layer -> [phrases, hidden]

    @property
    def fitted_layers(self) -> list[int]:
        return sorted(self.templates)

    def fit(self, vocabulary: TemplateVocabulary, layers: Any = "all") -> TemplateLens:
        few = [t.phrase for t in vocabulary.templates if len(t.contexts) < self.config.min_contexts]
        if few:
            raise ValueError(f"These phrases have fewer than {self.config.min_contexts} contexts: {few}")
        if len(vocabulary) < 2:
            raise ValueError("Templates are contrasts between phrases, so at least two are needed.")
        chosen, dim = resolve_layers(layers, self.model.get_num_layers()), self.model.get_hidden_size()
        moments = {layer: Moments(dim) for layer in chosen}
        means = {layer: [] for layer in chosen}
        for template in vocabulary.templates:
            finals = {layer: [] for layer in chosen}
            for context in template.contexts:
                cache = self.model.capture_activations(context, chosen)
                for layer in chosen:
                    finals[layer].append(cache[layer][0, -1])
            for layer in chosen:
                points = torch.stack(finals[layer])
                moments[layer].update(points)
                means[layer].append(points.double().mean(0))
        count = moments[chosen[0]].count
        if count <= dim:
            log.warning("template lens: %d contexts for %d dimensions; the ridge term dominates the covariance",
                        count, dim)
        self.templates = {}
        for layer in chosen:
            centred = torch.stack(means[layer]) - moments[layer].mean
            solved = torch.linalg.solve(moments[layer].regularized(self.config.ridge), centred.T).T
            self.templates[layer] = check_finite(solved.float(), f"templates at layer {layer}")
        self.phrases, self.categories = vocabulary.phrases, vocabulary.categories
        self.fit_info = {"num_phrases": len(vocabulary), "num_contexts": count,
                         "covariance_rank_deficient": count <= dim, "phrases": self.phrases,
                         "categories": self.categories, "model_dtype": str(self.model.dtype)}
        return self

    @torch.no_grad()
    def read(self, hidden: torch.Tensor, layer: int, top_k: int = 10) -> Readout:
        self.require_layer(layer)
        templates, hidden = self.templates[layer].to(hidden.device), hidden.float()
        if self.config.score == "cosine":
            templates = templates / templates.norm(dim=-1, keepdim=True)
            hidden = hidden / hidden.norm(dim=-1, keepdim=True)
        top = check_finite(hidden @ templates.T, "template scores").topk(min(top_k, len(self.phrases)), dim=-1)
        labels = [[[self.phrases[i] for i in pos] for pos in row] for row in top.indices.tolist()]
        categories = [[[self.categories[i] for i in pos] for pos in row] for row in top.indices.tolist()]
        return Readout(self.name, layer, labels, top.indices.cpu(), top.values.cpu(), self.config.score,
                       extra={"categories": categories})

    def directions(self, ids: list[int], layer: int) -> torch.Tensor:
        self.require_layer(layer)
        return self.templates[layer][ids]

    def concept_direction(self, concept: str, layer: int) -> torch.Tensor | None:
        lowered = [p.lower() for p in self.phrases]
        key = concept.strip().lower()
        return self.directions([lowered.index(key)], layer)[0] if key in lowered else None

    def state(self) -> dict[str, torch.Tensor]:
        return {f"templates.{k}": v for k, v in self.templates.items()}

    def load_state(self, tensors: dict[str, torch.Tensor]) -> None:
        self.templates = {int(k.split(".")[1]): v for k, v in tensors.items()}
        self.phrases, self.categories = self.fit_info["phrases"], self.fit_info["categories"]

    def describe(self) -> str:
        return json.dumps({k: v for k, v in self.fit_info.items() if k not in ("phrases", "categories")})
