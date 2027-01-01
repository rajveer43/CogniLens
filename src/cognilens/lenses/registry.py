"""Lens names and how each implementation relates to published work."""

from __future__ import annotations

from cognilens.lenses.base import Lens
from cognilens.lenses.j_lens import JLens
from cognilens.lenses.jpp_lens import JppLens
from cognilens.lenses.logit import LogitLens
from cognilens.lenses.oracle_lens import OracleLens
from cognilens.lenses.r_lens import RLens
from cognilens.lenses.template_lens import TemplateLens
from cognilens.lenses.v_lens import VLens

LENSES: dict[str, type[Lens]] = {c.name: c for c in (LogitLens, JLens, JppLens, RLens, TemplateLens, OracleLens,
                                                     VLens)}
# The lenses that read decoder residuals, which LensSuite and the experiments compare.
DECODER_LENSES = [name for name, c in LENSES.items() if c.stream == "decoder"]

PROVENANCE = {
    "logit": "Published method; exact.",
    "j": "Published method; matches the reference estimator. mode='low_rank' is a CogniLens extension.",
    "jpp": "Published method; routing and expert Jacobians match the reference code.",
    "r": "Published rules for RMSNorm and gated SiLU/GELU MLPs. Rules for LayerNorm, plain MLPs and Phi-3's "
         "fused MLP are CogniLens extensions, listed in fit_info.",
    "template": "Published formula. The passages, vocabulary size and ridge value are not the paper's.",
    "oracle": "No official code was used. mode='full' follows the published stages with unspecified details "
              "chosen by CogniLens; mode='lightweight' is an approximation.",
    "v": "Published estimator (V-Lens of MC-Lens), written from the paper's text; no official code was used. "
         "Counting chat-template tokens as text positions is a CogniLens reading; "
         "jacobian_aggregation='mean' is a CogniLens extension.",
}


def get_lens(name: str) -> type[Lens]:
    if name not in LENSES:
        raise ValueError(f"Unknown lens {name!r}; available: {sorted(LENSES)}")
    return LENSES[name]
