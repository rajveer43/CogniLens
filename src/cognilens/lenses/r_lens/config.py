from cognilens.lenses.j_lens.config import JLensConfig


class RLensConfig(JLensConfig):
    ln_rule: bool = True
    identity_rule: bool = True
    half_rule: bool = True
    allow_extensions: bool = True  # rules for LayerNorm, plain MLPs and fused gated MLPs; recorded in fit_info
