"""The interface shared by all lenses. Only the interface is shared; each method has its own maths."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import torch
from pydantic import BaseModel, ConfigDict
from safetensors import safe_open
from safetensors.torch import save_file

from cognilens.models.base import CogniModel


class NotFittedError(RuntimeError):
    """A lens that needs fitting was used before ``fit`` or ``load``."""


class NumericalInstabilityError(RuntimeError):
    """A fit or readout produced NaN or infinite values."""


class LensConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


@dataclass
class Readout:
    """Top-k entries for every selected position of one layer. This is correlational evidence only."""

    lens: str
    layer: int
    labels: list[list[list[str]]]  # [batch][position][k]
    indices: torch.Tensor  # [batch, position, k]
    scores: torch.Tensor  # [batch, position, k]
    score_kind: str  # "probability", "projection", ...
    entropy: torch.Tensor | None = None  # nats, [batch, position]
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        out = asdict(self)
        for key in ("indices", "scores", "entropy"):
            out[key] = None if out[key] is None else out[key].tolist()
        return out


def check_finite(tensor: torch.Tensor, what: str) -> torch.Tensor:
    if not torch.isfinite(tensor).all():
        raise NumericalInstabilityError(
            f"{what} contains NaN or infinite values. Try a higher precision (bfloat16 or float32)."
        )
    return tensor


class Lens(ABC):
    name: ClassVar[str]
    requires_fitting: ClassVar[bool] = True
    stream: ClassVar[str] = "decoder"  # what ``read`` takes: "decoder" residuals or "vision" encoder states
    config_class: ClassVar[type[LensConfig]] = LensConfig

    def __init__(self, model: CogniModel, config: LensConfig | None = None):
        self.model = model
        self.config = config or self.config_class()
        self.fit_info: dict[str, Any] = {}

    @property
    @abstractmethod
    def fitted_layers(self) -> list[int]:
        """Layers this lens can read."""

    @property
    def is_fitted(self) -> bool:
        return bool(self.fitted_layers)

    @abstractmethod
    def read(self, hidden: torch.Tensor, layer: int, top_k: int = 10) -> Readout:
        """Read residuals ``[batch, position, hidden]`` taken after block ``layer``."""

    @abstractmethod
    def directions(self, ids: list[int], layer: int) -> torch.Tensor:
        """``[len(ids), hidden]`` residual-space vectors for vocabulary entries, for interventions."""

    def concept_direction(self, concept: str, layer: int) -> torch.Tensor | None:
        """A direction for ``concept``, or ``None`` if this lens cannot represent it."""
        del concept, layer
        return None

    def require_layer(self, layer: int) -> None:
        if self.requires_fitting and not self.is_fitted:
            raise NotFittedError(
                f"The {self.name!r} lens has not been fitted for {self.model.name}. "
                f"Call lens.fit(...) or lens.load(path) first."
            )
        if layer not in self.fitted_layers:
            raise NotFittedError(f"The {self.name!r} lens covers layers {self.fitted_layers}, not layer {layer}.")

    # --- persistence -----------------------------------------------------------------------
    def state(self) -> dict[str, torch.Tensor]:
        return {}

    def load_state(self, tensors: dict[str, torch.Tensor]) -> None:
        del tensors

    def identity(self) -> dict[str, Any]:
        """What a checkpoint must match to be loaded."""
        return {"lens": self.name, "model": self.model.name, "hidden_size": self.model.get_hidden_size(),
                "num_layers": self.model.get_num_layers()}

    def save(self, path: str | Path) -> None:
        if self.requires_fitting and not self.is_fitted:
            raise NotFittedError(f"Refusing to save the {self.name!r} lens: it has not been fitted.")
        meta = self.identity() | {"config": self.config.model_dump(mode="json"), "fit_info": self.fit_info}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tensors = {k: v.detach().cpu().contiguous().clone() for k, v in self.state().items()}
        save_file(tensors, str(path), metadata={"cognilens": json.dumps(meta)})

    def load(self, path: str | Path) -> Lens:
        with safe_open(str(path), framework="pt") as f:
            meta = json.loads((f.metadata() or {}).get("cognilens", "{}"))
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        expected = self.identity()
        wrong = {k: (meta.get(k), v) for k, v in expected.items() if meta.get(k) != v}
        if wrong:
            raise ValueError(f"{path} does not match this lens and model (found, expected): {wrong}")
        self.config = self.config_class(**meta["config"])
        self.fit_info = meta["fit_info"]
        self.load_state(tensors)
        return self


class VocabularyLens(Lens):
    """A lens read through the model's own unembedding: ``softmax(unembed(transport(h)))``."""

    excluded_ids: torch.Tensor | None = None

    @abstractmethod
    def transport(self, hidden: torch.Tensor, layer: int) -> torch.Tensor:
        """Map a layer-``layer`` residual into the final-layer basis."""

    def logits(self, hidden: torch.Tensor, layer: int) -> torch.Tensor:
        self.require_layer(layer)
        return check_finite(self.model.unembed(self.transport(hidden, layer)).float(), f"{self.name} logits")

    @torch.no_grad()
    def read(self, hidden: torch.Tensor, layer: int, top_k: int = 10) -> Readout:
        log_probs = self.logits(hidden, layer).log_softmax(-1)
        entropy = -(log_probs.exp() * log_probs).sum(-1)
        ranked = log_probs
        if self.excluded_ids is not None:
            ranked = log_probs.index_fill(-1, self.excluded_ids.to(log_probs.device), float("-inf"))
        top = ranked.topk(min(top_k, ranked.shape[-1]), dim=-1)
        tokenizer = self.model.tokenizer
        decode = (lambda i: tokenizer.decode([i])) if tokenizer is not None else str
        labels = [[[decode(i) for i in pos] for pos in row] for row in top.indices.tolist()]
        return Readout(self.name, layer, labels, top.indices.cpu(), top.values.exp().cpu(), "probability",
                       entropy.cpu())

    def concept_direction(self, concept: str, layer: int) -> torch.Tensor | None:
        """Only single-token concepts: a first-token fragment would stand for other words too."""
        tokenizer = self.model.get_tokenizer()
        for form in (" " + concept.strip(), concept.strip()):
            ids = tokenizer.encode(form, add_special_tokens=False)
            if len(ids) == 1:
                return self.directions(ids, layer)[0]
        return None

    def head_rows(self, ids: list[int]) -> torch.Tensor:
        return self.model.get_unembedding().weight[ids].detach().float().cpu()
