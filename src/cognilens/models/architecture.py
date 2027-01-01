"""Architecture discovery: find the decoder blocks, final norm and vocabulary head of a model.

Discovery is structural. Known module paths are tried first, then the longest homogeneous
``ModuleList`` outside vision/audio towers. Anything not found is reported, never guessed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from torch import nn

_LAYER_PATHS = (
    "model.layers", "model.language_model.layers", "language_model.model.layers",
    "model.decoder.layers", "transformer.h", "transformer.blocks", "gpt_neox.layers",
    "backbone.layers", "layers", "h",
)
_NORM_NAMES = ("norm", "final_layernorm", "final_layer_norm", "ln_f", "norm_f", "final_norm")
_NON_TEXT = {"vision_tower", "vision_model", "visual", "audio_tower", "encoder"}


class UnsupportedArchitectureError(RuntimeError):
    """The model lacks a component CogniLens needs; ``missing`` names each one."""

    def __init__(self, model_class: str, missing: list[str]):
        self.missing = missing
        super().__init__(
            f"{model_class} is not supported: could not find {'; '.join(missing)}. "
            "CogniLens needs a decoder-only transformer with a list of residual blocks, a final "
            "normalization beside it, input embeddings and a vocabulary head. If the model has them "
            "under other names, pass overrides={'layers': 'path', 'final_norm': 'path', 'unembedding': 'path'} "
            "(vision-language models also take 'vision_layers')."
        )


@dataclass(frozen=True)
class ArchitectureSpec:
    model_class: str
    model_type: str
    layers_path: str
    final_norm_path: str
    unembedding_path: str
    num_layers: int
    hidden_size: int
    vocab_size: int
    block_class: str
    final_norm_class: str
    tied_embeddings: bool
    final_logit_softcap: float | None = None
    logit_multiplier: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


def get_path(root: nn.Module, path: str) -> nn.Module | None:
    node: object = root
    for part in path.split("."):
        node = getattr(node, part, None)
        if node is None:
            return None
    return node if isinstance(node, nn.Module) else None


def _find_layers(model: nn.Module) -> str | None:
    for path in _LAYER_PATHS:
        node = get_path(model, path)
        if isinstance(node, nn.ModuleList) and len(node):
            return path
    candidates = [
        (len(m), name) for name, m in model.named_modules()
        if isinstance(m, nn.ModuleList) and len(m) and len({type(c) for c in m}) == 1
        and _NON_TEXT.isdisjoint(name.split("."))
    ]
    return max(candidates)[1] if candidates else None


def _name_of(model: nn.Module, target: nn.Module | None) -> str | None:
    if target is None:
        return None
    return next((name for name, module in model.named_modules() if module is target), None)


def discover_architecture(model: nn.Module, overrides: dict[str, str] | None = None) -> ArchitectureSpec:
    overrides = overrides or {}
    unknown = set(overrides) - {"layers", "final_norm", "unembedding"}
    if unknown:
        raise ValueError(f"Unknown architecture overrides: {sorted(unknown)}")
    missing: list[str] = []

    layers_path = overrides.get("layers") or _find_layers(model)
    layers = get_path(model, layers_path) if layers_path else None
    if not isinstance(layers, nn.ModuleList):
        missing.append("a list of decoder blocks")

    norm_path = overrides.get("final_norm")
    if norm_path is None and layers_path:
        prefix = layers_path.rpartition(".")[0]
        paths = [f"{prefix}.{name}" if prefix else name for name in _NORM_NAMES]
        norm_path = next((p for p in paths if get_path(model, p) is not None), None)
    norm = get_path(model, norm_path) if norm_path else None
    if norm is None:
        missing.append("a final normalization module")

    embeddings = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if embeddings is None:
        missing.append("input embeddings")

    head_path = overrides.get("unembedding")
    if head_path is None and hasattr(model, "get_output_embeddings"):
        head_path = _name_of(model, model.get_output_embeddings())
    head = get_path(model, head_path) if head_path else None
    if getattr(head, "weight", None) is None:
        missing.append("a vocabulary output head")

    if missing:
        raise UnsupportedArchitectureError(type(model).__name__, missing)

    config = getattr(model, "config", None)
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    multiplier = 1.0
    if getattr(text_config, "logit_scale", None) is not None:  # Cohere
        multiplier = float(text_config.logit_scale)
    elif getattr(text_config, "logits_scaling", None):  # Granite divides
        multiplier = 1.0 / float(text_config.logits_scaling)

    # The head's input width is the residual width; shapes are read from modules, except that
    # quantized weights are packed, so prefer the declared feature counts when they exist.
    hidden = getattr(head, "in_features", None) or head.weight.shape[1]
    vocab = getattr(head, "out_features", None) or head.weight.shape[0]
    return ArchitectureSpec(
        model_class=type(model).__name__,
        model_type=getattr(config, "model_type", "unknown"),
        layers_path=layers_path, final_norm_path=norm_path, unembedding_path=head_path,
        num_layers=len(layers), hidden_size=int(hidden), vocab_size=int(vocab),
        block_class=type(layers[0]).__name__, final_norm_class=type(norm).__name__,
        tied_embeddings=head.weight is getattr(embeddings, "weight", None),
        final_logit_softcap=getattr(text_config, "final_logit_softcapping", None),
        logit_multiplier=multiplier,
    )
