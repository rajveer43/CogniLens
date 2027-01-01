"""V-Lens: read concepts from a vision encoder's intermediate states in the decoder's vocabulary.

V-Lens is the vision half of MC-Lens:

    Jiahao Huang and Jun Wang, "Probing the 'Conscious' Mind: Selective Access and Global Workspace
    in Vision-Language Models", 2026. https://arxiv.org/abs/2611.26590

For vision layer ``l``, patches ``P_i`` and decoder text positions ``Q_i`` of example ``i``, the lens
is the averaged Jacobian of the final decoder state (before the final norm) with respect to the
encoder state (Eq. 7), taken through the connector and the whole decoder:

    J_l = mean_i mean_{p in P_i} sum_{q in Q_i} d h_L^D[q] / d h_l^E[p]

A state is read with the decoder's own final norm and unembedding (Eqs. 9 and 13):

    lens_l(h) = softmax(W_U norm(J_l (h - mu_l)))

``mu_l`` is the mean patch state over ordinary reference images, or zero without reference centring.

The paper's text positions can be read as including the chat template or not. CogniLens uses every
decoder position that is not an image placeholder, after the J-Lens exclusions (padding, the first
``skip_first`` positions and the last).
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from typing import Any, Literal

import torch
from pydantic import Field
from tqdm.auto import tqdm

from cognilens.activations.hooks import block_hidden, record_residuals, replace_hidden, resolve_layers
from cognilens.lenses.base import LensConfig, NotFittedError, Readout, check_finite
from cognilens.lenses.j_lens.lens import LinearMapLens
from cognilens.models.vision import CogniVisionModel

log = logging.getLogger(__name__)


class VLensConfig(LensConfig):
    k: int = Field(10, ge=1, description="Concepts returned by read() when top_k is not given.")
    layer_range: tuple[int, int] | None = Field(
        None, description="First and last vision layer to fit, inclusive; negatives count from the end. "
                          "None fits every layer that affects the decoder.")
    jacobian_aggregation: Literal["sum", "mean"] = Field(
        "sum", description="Over decoder text positions. 'sum' is the paper's Eq. 7; 'mean' is a CogniLens "
                           "extension that stops long texts from weighing more. Patches are always averaged.")
    skip_first: int = Field(16, ge=0, description="Early decoder positions left out: attention sinks.")
    rows_per_pass: int = Field(8, ge=1, description="Jacobian rows per backward pass; lower it to save memory.")


class VLens(LinearMapLens):
    """V-Lens (Huang and Wang, 2026; arXiv:2611.26590): ``softmax(W_U norm(J_l (h_l - mu_l)))``.

    ``read`` takes vision encoder states ``[row, patch, hidden]`` from
    :meth:`CogniVisionModel.capture_vision`. Pass a single patch to ask what is readable at that place,
    or the mean over patches for the whole image. Readouts are correlational evidence only.
    """

    name = "v"
    stream = "vision"
    config_class = VLensConfig

    def __init__(self, model: CogniVisionModel, config: VLensConfig | None = None):
        if not isinstance(model, CogniVisionModel):
            raise TypeError("V-Lens reads a vision encoder. Load the model with CogniVisionModel.from_pretrained().")
        super().__init__(model, config)
        self.reference: dict[int, torch.Tensor] = {}  # layer -> mu_l, [vision hidden]

    # --- reading ---------------------------------------------------------------------------
    def transport(self, hidden: torch.Tensor, layer: int) -> torch.Tensor:
        self.require_layer(layer)
        width = self.jacobians[layer].shape[1]
        if hidden.shape[-1] != width:
            raise ValueError(f"V-Lens reads vision encoder states of width {width}, got {hidden.shape[-1]}. "
                             "Take them from model.capture_vision().")
        hidden = hidden.float()
        if layer in self.reference:
            hidden = hidden - self.reference[layer].to(hidden.device)
        return super().transport(hidden, layer)

    def read(self, hidden: torch.Tensor, layer: int, top_k: int | None = None) -> Readout:
        """The top concepts of each patch state. ``top_k`` defaults to ``config.k``."""
        out = super().read(hidden, layer, self.config.k if top_k is None else top_k)
        out.extra["centred"] = layer in self.reference
        return out

    # --- fitting ---------------------------------------------------------------------------
    def fit(self, examples: Sequence[Any], layers: Any = None, progress: bool = False) -> VLens:
        """Average the Jacobian over ``examples``: one image with its question and answer each.

        See :class:`CogniVisionModel` for the accepted forms. The paper uses A-OKVQA examples.
        ``layers`` overrides ``config.layer_range``.
        """
        chosen, requested = self._fit_layers(layers)
        total: dict[int, torch.Tensor] = {}
        digest, used, skipped, unused = hashlib.sha256(), 0, 0, []
        for example in tqdm(examples, disable=not progress, desc="v lens"):
            encoded = self.model.encode(example)
            if "pixel_values" not in encoded:
                raise ValueError("Every V-Lens fitting example needs an image.")
            if encoded["input_ids"].shape[0] != 1:
                raise ValueError("Jacobians are estimated one example at a time.")
            positions = self._text_positions(encoded)
            if not len(positions):
                skipped += 1
                continue
            jacobians = self._example_jacobian(encoded, positions, chosen)
            without_effect = [layer for layer in chosen if layer not in jacobians]
            if without_effect:
                message = (f"Vision layers {without_effect} do not affect the decoder. Some models take their image "
                           "features from an earlier layer.")
                if requested or not jacobians:
                    raise ValueError(message)
                log.warning("%s They are left out.", message)
                unused, chosen = without_effect, sorted(jacobians)
            total = {layer: total.get(layer, 0) + j for layer, j in jacobians.items()}
            for key in ("input_ids", "pixel_values"):
                digest.update(encoded[key].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            used += 1
        if skipped:
            log.warning("v: skipped %d examples with no text position after the image and skip_first=%d",
                        skipped, self.config.skip_first)
        if not used:
            raise ValueError("No example has a text position after its image once skip_first="
                             f"{self.config.skip_first} positions and the last one are left out.")
        self.jacobians = {layer: check_finite(total[layer] / used, f"v Jacobian at vision layer {layer}")
                          for layer in chosen}
        self.reference = {}
        self.fit_info = {"num_examples": used, "corpus_sha256": digest.hexdigest(),
                         "target_layer": self.model.get_num_layers() - 1, "layers_without_effect": unused,
                         "model_dtype": str(self.model.dtype), "accumulation_dtype": "torch.float32",
                         "approximation": "none"}
        return self

    @torch.no_grad()
    def fit_reference(self, examples: Sequence[Any]) -> VLens:
        """Reference centring (Eq. 11): store the mean patch state of ordinary images at every fitted layer.

        The paper finds that without it, image readouts are dominated by words that suit any picture.
        """
        if not self.is_fitted:
            raise NotFittedError("Fit or load the 'v' lens before its reference states.")
        total: dict[int, torch.Tensor] = {}
        count = 0
        for example in examples:
            states = self.model.capture_vision(example, self.fitted_layers)
            total = {k: total.get(k, 0) + v.float().mean((0, 1)) for k, v in states.items()}
            count += 1
        if not count:
            raise ValueError("Reference centring needs at least one image.")
        self.reference = {k: check_finite(v / count, f"v reference at vision layer {k}") for k, v in total.items()}
        self.fit_info["num_reference_images"] = count
        return self

    def _fit_layers(self, layers: Any) -> tuple[list[int], bool]:
        """The layers to fit, and whether the user named them."""
        total = self.model.get_num_vision_layers()
        if layers is None and self.config.layer_range is not None:
            first, last = (resolve_layers(i, total)[0] for i in self.config.layer_range)
            if first > last:
                raise ValueError(f"layer_range {self.config.layer_range} starts after it ends.")
            return list(range(first, last + 1)), True
        return resolve_layers(layers, total), layers not in (None, "all")

    def _text_positions(self, encoded: dict[str, torch.Tensor]) -> torch.Tensor:
        """Q: not padding, not among the first ``skip_first``, not the last, not an image placeholder.

        Empty if none of them follows the image: a causal decoder could not see it from any.
        """
        ids = encoded["input_ids"][0]
        real = encoded["attention_mask"][0].nonzero()[:, 0]
        kept = real[self.config.skip_first:-1]
        kept = kept[ids[kept] != self.model.image_token_id]
        image = (ids == self.model.image_token_id).nonzero()
        return kept if len(image) and (kept > image[0, 0]).any() else kept[:0]

    def _example_jacobian(self, encoded: dict[str, torch.Tensor], positions: torch.Tensor,
                          layers: list[int]) -> dict[int, torch.Tensor]:
        """``{layer: [decoder hidden, vision hidden]}``; layers the decoder never sees are left out.

        The example is repeated ``rows_per_pass`` times, so that each copy gives one row of every
        layer's Jacobian in the same backward pass.
        """
        copies = self.config.rows_per_pass
        batch = {k: torch.cat([v] * copies) for k, v in encoded.items()}
        blocks, last = self.model.get_vision_layers(), self.model.get_num_layers() - 1

        def start_graph(_module, _args, output):
            return replace_hidden(output, block_hidden(output).detach().requires_grad_(True))

        # The autograd graph starts at the first fitted layer, so earlier layers hold no memory. ``prepend``
        # makes models that collect intermediate features see the same tensor as the next block.
        handle = blocks[min(layers)].register_forward_hook(start_graph, prepend=True)
        try:
            with torch.enable_grad(), record_residuals(blocks, layers, detach=False) as states, \
                    record_residuals(self.model.get_layers(), [last], detach=False) as final:
                self.model.forward_inputs(batch)
        finally:
            handle.remove()
        target, sources = final[last], [states[layer] for layer in layers]
        if not target.requires_grad:
            return {}
        dim, width = target.shape[-1], self.model.get_vision_hidden_size()
        positions = positions.to(target.device)
        out = {layer: torch.zeros(dim, width) for layer in layers}
        for start in range(0, dim, copies):
            count = min(copies, dim - start)
            cotangent = torch.zeros_like(target)
            row = torch.arange(count, device=target.device)[:, None]
            cotangent[row, positions[None], start + row] = 1.0
            grads = torch.autograd.grad(target, sources, cotangent, retain_graph=start + count < dim,
                                        allow_unused=True)
            for layer, grad in zip(layers, grads, strict=True):
                if grad is None:
                    continue
                per_copy = self.model.patch_states(grad).reshape(copies, -1, width)
                out[layer][start:start + count] = per_copy[:count].float().mean(1).cpu()
        scale = len(positions) if self.config.jacobian_aggregation == "mean" else 1
        return {layer: j / scale for layer, j in out.items() if j.any()}  # all zero: the decoder never saw it

    # --- persistence -----------------------------------------------------------------------
    def identity(self) -> dict[str, Any]:
        return super().identity() | {"vision_hidden_size": self.model.get_vision_hidden_size(),
                                     "vision_num_layers": self.model.get_num_vision_layers()}

    def state(self) -> dict[str, torch.Tensor]:
        return super().state() | {f"reference.{k}": v for k, v in self.reference.items()}

    def load_state(self, tensors: dict[str, torch.Tensor]) -> None:
        super().load_state(tensors)
        self.reference = {int(k.split(".")[1]): v for k, v in tensors.items() if k.startswith("reference.")}
