"""R-Lens (Blank & Bhatia, 2026): the J-Lens estimator run through a relevance-propagation graph."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from cognilens.lenses.j_lens.lens import JLens
from cognilens.lenses.r_lens.config import RLensConfig
from cognilens.lenses.r_lens.relevance import relevance_graph


def rule_options(config: Any) -> dict[str, bool]:
    return {k: getattr(config, k) for k in ("ln_rule", "identity_rule", "half_rule", "allow_extensions")}


class RLens(JLens):
    name = "r"
    config_class = RLensConfig

    def surgery(self):
        return relevance_graph(self.model, **rule_options(self.config))

    def fit(self, prompts: Sequence[Any], layers: Any = None, progress: bool = False) -> RLens:
        with self.surgery() as report:
            pass  # fail before the corpus is processed, and record which modules get which rule
        super().fit(prompts, layers, progress)
        self.fit_info["relevance"] = {
            "ln_rule_modules": len(report.ln_rule), "mlp_rule_modules": len(report.mlp_rule),
            "extension_modules": report.extensions, "published_rules_only": not report.extensions}
        return self
