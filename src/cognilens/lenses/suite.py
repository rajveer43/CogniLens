"""Run several lenses on the same activations."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cognilens.activations.hooks import resolve_layers
from cognilens.lenses.base import Lens, LensConfig, NotFittedError, Readout
from cognilens.lenses.registry import PROVENANCE, get_lens
from cognilens.models.base import CogniModel


@dataclass
class AnalysisResult:
    model: str
    layers: dict[int, dict[str, Readout]]
    skipped: dict[str, list[int]]  # lens -> requested layers it does not cover
    metadata: dict[str, Any]

    def to_dict(self) -> dict:
        return {"model": self.model, "metadata": self.metadata, "skipped": self.skipped,
                "layers": {k: {n: r.to_dict() for n, r in v.items()} for k, v in self.layers.items()}}

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))


class LensSuite:
    def __init__(self, model: CogniModel, lenses: Iterable[str | Lens] = ("logit",),
                 configs: dict[str, LensConfig] | None = None):
        configs = configs or {}
        self.model = model
        self.lenses: dict[str, Lens] = {}
        for item in lenses:
            kind = item if isinstance(item, Lens) else get_lens(item)
            if kind.stream != "decoder":
                raise ValueError(f"The {kind.name!r} lens reads the {kind.stream} encoder, not decoder residuals, "
                                 "so it cannot join a LensSuite. Use it on its own.")
            lens = item if isinstance(item, Lens) else get_lens(item)(model, configs.get(item))
            if lens.model is not model:
                raise ValueError(f"The {lens.name!r} lens was built for another CogniModel.")
            self.lenses[lens.name] = lens
        if not self.lenses:
            raise ValueError("Choose at least one lens.")

    def __getitem__(self, name: str) -> Lens:
        return self.lenses[name]

    def status(self) -> dict[str, dict[str, Any]]:
        return {n: {"fitted": x.is_fitted, "layers": x.fitted_layers, "provenance": PROVENANCE.get(n, "custom")}
                for n, x in self.lenses.items()}

    def require_fitted(self, names: Iterable[str] | None = None) -> None:
        missing = [n for n in (names or self.lenses) if not self.lenses[n].is_fitted]
        if missing:
            raise NotFittedError(
                f"These lenses must be fitted first: {missing}. Use suite['{missing[0]}'].fit(...) or .load(path), "
                f"or leave them out with lenses=[...].")

    def fit(self, corpus: list[Any], *, labelled: list[Any] | None = None, vocabulary: Any = None,
            layers: Any = None, progress: bool = False) -> LensSuite:
        """Fit every unfitted lens. J++ needs ``labelled`` prompts and the Template Lens a ``vocabulary``."""
        needs = {"jpp": ("labelled", labelled), "template": ("vocabulary", vocabulary)}
        pending = [n for n, x in self.lenses.items() if not x.is_fitted]
        absent = [f"{n} needs {needs[n][0]}=..." for n in pending if n in needs and needs[n][1] is None]
        if absent:
            raise ValueError("; ".join(absent))
        for name in pending:
            lens = self.lenses[name]
            if name == "jpp":
                lens.fit(corpus, labelled, layers, progress)
            elif name == "template":
                lens.fit(vocabulary, "all" if layers is None else layers)
            elif name == "oracle":
                lens.fit(corpus, progress)
            else:
                lens.fit(corpus, layers, progress)
        return self

    def analyze(self, text: Any, layers: Any = "all", top_k: int = 10, lenses: Iterable[str] | None = None,
                positions: Iterable[int] | None = None) -> AnalysisResult:
        """Read ``text`` (one or several prompts). ``positions`` index tokens and may be negative.

        Batched prompts are padded, so negative positions need prompts of equal length or left padding.
        """
        names = list(lenses) if lenses is not None else list(self.lenses)
        unknown = [n for n in names if n not in self.lenses]
        if unknown:
            raise ValueError(f"Lenses {unknown} are not in this suite, which has {list(self.lenses)}.")
        self.require_fitted(names)
        wanted = resolve_layers(layers, self.model.get_num_layers())
        cache = self.model.capture_activations(text, wanted, offload=False)
        length = cache.input_ids.shape[1]
        chosen = list(range(length)) if positions is None else list(positions)
        if any(not -length <= p < length for p in chosen) or not chosen:
            raise ValueError(f"positions {chosen} are invalid for {length} tokens")
        chosen = [p % length for p in chosen]
        if positions is not None and not cache.attention_mask[:, chosen].all():
            raise ValueError("A selected position is padding in at least one prompt; analyze those prompts separately.")
        out: dict[int, dict[str, Readout]] = {layer: {} for layer in wanted}
        skipped: dict[str, list[int]] = {}
        for name in names:
            lens = self.lenses[name]
            for layer in wanted:
                if layer in lens.fitted_layers:
                    out[layer][name] = lens.read(cache[layer][:, chosen], layer, top_k)
                else:
                    skipped.setdefault(name, []).append(layer)
        return AnalysisResult(self.model.name, out, skipped, {
            "precision": str(self.model.dtype), "device": str(self.model.device), "sequence_length": length,
            "positions": chosen, "attention_mask": cache.attention_mask.tolist(), "evidence": "correlational",
            "lens_status": self.status()})
