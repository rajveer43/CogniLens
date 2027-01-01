import pytest
import torch
from conftest import IMAGE_TOKEN, build, build_vision, vision_example

from cognilens import CogniVisionModel, ExperimentConfig, LensSuite
from cognilens.activations.hooks import record_residuals
from cognilens.lenses import get_lens
from cognilens.lenses.base import NotFittedError
from cognilens.lenses.v_lens import VLens, VLensConfig

CFG = dict(skip_first=2, rows_per_pass=5)  # 5 does not divide the hidden size, so the last pass is partial
# LLaVA takes its features from the last layer but one, so its last vision layer never reaches the decoder.
LAYERS = {"qwen3_vl": [0, 1, 2], "llava": [0, 1], "smolvlm": [0, 1, 2], "gemma3": [0, 1, 2]}
PATCHES = {"qwen3_vl": 16, "llava": 4, "smolvlm": 16, "gemma3": 16}


@pytest.fixture
def vlm():
    return build_vision("qwen3_vl")


def fitted(model, arch="qwen3_vl", seeds=(0,), **config):
    return VLens(model, VLensConfig(**CFG | config)).fit([vision_example(arch, s) for s in seeds])


def text_positions(ids, skip):
    keep = torch.arange(ids.shape[1])[skip:-1]
    return keep[ids[0, keep] != IMAGE_TOKEN]


def brute_force(model, example, layers, skip):
    """Eq. 7 for one example, one backward pass for every text position and output dimension."""
    encoded = model.encode(example)
    encoded["pixel_values"] = encoded["pixel_values"].clone().requires_grad_(True)
    last = model.get_num_layers() - 1
    with torch.enable_grad(), record_residuals(model.get_vision_layers(), layers, detach=False) as states, \
            record_residuals(model.get_layers(), [last], detach=False) as final:
        model.model(**encoded, use_cache=False)
    target, sources = final[last], [states[layer] for layer in layers]
    out = [0.0] * len(layers)
    for q in text_positions(encoded["input_ids"], skip).tolist():
        rows = [torch.autograd.grad(target[0, q, i], sources, retain_graph=True) for i in range(target.shape[-1])]
        for n in range(len(layers)):
            jacobian = torch.stack([model.patch_states(row[n]) for row in rows])  # [out, rows, patches, in]
            out[n] = out[n] + jacobian.flatten(1, 2).mean(1)
    return out


def test_vision_tower_is_found(vision_arch):
    model = build_vision(vision_arch)
    model.verify()
    assert model.get_num_vision_layers() == 3 and model.get_vision_hidden_size() == 24
    assert model.prefix_tokens == (1 if vision_arch == "llava" else 0)
    states = model.capture_vision(vision_example(vision_arch))
    assert sorted(states) == [0, 1, 2]
    assert states[0].shape == (1, PATCHES[vision_arch], 24)


def test_matches_brute_force(vision_arch):
    model, layers = build_vision(vision_arch), LAYERS[vision_arch]
    examples = [vision_example(vision_arch, seed) for seed in (0, 1)]
    lens = VLens(model, VLensConfig(**CFG)).fit(examples)
    assert lens.fitted_layers == layers
    assert lens.fit_info["layers_without_effect"] == [i for i in range(3) if i not in layers]
    first, second = (brute_force(model, e, layers, 2) for e in examples)
    for layer, a, b in zip(layers, first, second, strict=True):
        assert torch.allclose(lens.jacobians[layer], (a + b) / 2, atol=1e-5)
        assert lens.jacobians[layer].shape == (32, 24) and lens.jacobians[layer].abs().max() > 0


def test_matches_finite_differences(vision_arch):
    """No autograd: shift every patch by the same small vector and watch the decoder's text positions."""
    model = build_vision(vision_arch)
    model.model.double()
    example = vision_example(vision_arch)
    lens = VLens(model, VLensConfig(**CFG)).fit([example])
    keep, last = text_positions(example["input_ids"], 2), model.get_num_layers() - 1
    step = torch.randn(24, generator=torch.Generator().manual_seed(3), dtype=torch.float64)

    def run(layer, scale):
        def shift(_module, _args, output):
            hidden = (output[0] if isinstance(output, tuple) else output).clone()
            hidden[..., model.prefix_tokens:, :] += scale * step
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

        handle = model.get_vision_layers()[layer].register_forward_hook(shift, prepend=True)
        try:
            return model.forward_with_cache(example, layers=last)[last][0, keep].sum(0)
        finally:
            handle.remove()

    for layer in lens.fitted_layers:
        # Eager attention rounds to float32, so a much smaller step would only measure that noise.
        slope = (run(layer, 1e-3) - run(layer, -1e-3)) / 2e-3 / PATCHES[vision_arch]
        assert slope.norm() > 0 and (lens.jacobians[layer].double() @ step - slope).norm() < 1e-3 * slope.norm()


def test_readout_is_the_unembedded_transport(vlm):
    lens = fitted(vlm, k=3)
    hidden = vlm.capture_vision(vision_example("qwen3_vl", 4))[1]
    out = lens.read(hidden, 1)
    probs = vlm.unembed(hidden @ lens.jacobians[1].T).float().softmax(-1)
    assert out.lens == "v" and out.layer == 1 and out.score_kind == "probability" and not out.extra["centred"]
    assert out.indices.shape == (1, 16, 3) and len(out.labels[0]) == 16 and len(out.labels[0][0]) == 3
    assert torch.allclose(out.scores, probs.topk(3).values, atol=1e-5)
    assert torch.allclose(out.entropy, -(probs * probs.log()).sum(-1), atol=1e-4)
    assert lens.read(hidden.mean(1, keepdim=True), 1, top_k=5).indices.shape == (1, 1, 5)
    assert lens.directions([5, 6], 1).shape == (2, 24)
    assert torch.allclose(lens.directions([5], 1)[0], vlm.get_unembedding().weight[5] @ lens.jacobians[1])


def test_reference_centring_subtracts_the_mean_patch_state(vlm):
    lens = fitted(vlm)
    hidden = vlm.capture_vision(vision_example("qwen3_vl", 4))[2]
    references = [vision_example("qwen3_vl", s) for s in (7, 8)]
    mean = torch.stack([vlm.capture_vision(r)[2].mean((0, 1)) for r in references]).mean(0)
    plain = lens.read(hidden - mean, 2)
    centred = lens.fit_reference(references).read(hidden, 2)
    assert centred.extra["centred"] and lens.fit_info["num_reference_images"] == 2
    assert torch.allclose(centred.scores, plain.scores, atol=1e-5) and torch.equal(centred.indices, plain.indices)


def test_fitting_later_layers_alone_gives_the_same_matrices(vision_arch):
    model, layers = build_vision(vision_arch), LAYERS[vision_arch]
    every, late = fitted(model, vision_arch), VLens(model, VLensConfig(**CFG))
    late.fit([vision_example(vision_arch)], layers=layers[1:])
    assert late.fitted_layers == layers[1:]
    for layer in late.fitted_layers:
        assert torch.allclose(late.jacobians[layer], every.jacobians[layer], atol=1e-6)


def test_layer_selection_and_aggregation(vlm):
    assert fitted(vlm, layer_range=(1, -1)).fitted_layers == [1, 2]
    example = vision_example("qwen3_vl")
    assert VLens(vlm, VLensConfig(**CFG, layer_range=(1, 2))).fit([example], layers=[0]).fitted_layers == [0]
    count = len(text_positions(example["input_ids"], 2))
    assert torch.allclose(fitted(vlm, jacobian_aggregation="mean").jacobians[0], fitted(vlm).jacobians[0] / count)
    with pytest.raises(ValueError, match="starts after"):
        fitted(vlm, layer_range=(2, 1))
    with pytest.raises(ValueError, match="do not affect the decoder"):
        VLens(build_vision("llava"), VLensConfig(**CFG)).fit([vision_example("llava")], layers=[2])


def test_text_that_only_precedes_the_image_is_not_averaged_in(vlm):
    example = vision_example("qwen3_vl")
    text = example["input_ids"][0][example["input_ids"][0] != IMAGE_TOKEN]
    last = torch.cat([text[:8], torch.full((4,), IMAGE_TOKEN), text[8:]])[None]  # only the final token follows
    late = dict(example, input_ids=last, mm_token_type_ids=(last == IMAGE_TOKEN).long())
    with pytest.raises(ValueError, match="after its image"):
        VLens(vlm, VLensConfig(**CFG)).fit([late])
    lens = VLens(vlm, VLensConfig(**CFG)).fit([late, example])
    assert lens.fit_info["num_examples"] == 1 and torch.equal(lens.jacobians[0], fitted(vlm).jacobians[0])


def test_refusals(vlm, ids):
    assert get_lens("v") is VLens
    lens = VLens(vlm, VLensConfig(**CFG))
    hidden = vlm.capture_vision(vision_example("qwen3_vl"))[0]
    with pytest.raises(NotFittedError):
        lens.read(hidden, 0)
    with pytest.raises(NotFittedError):
        lens.fit_reference([vision_example("qwen3_vl")])
    with pytest.raises(ValueError, match="needs an image"):
        lens.fit([ids[:1]])
    with pytest.raises(ValueError, match="after its image"):
        VLens(vlm).fit([vision_example("qwen3_vl")])  # 13 tokens, skip_first=16
    lens.fit([vision_example("qwen3_vl")], layers=[1])
    with pytest.raises(NotFittedError, match="covers layers"):
        lens.read(hidden, 0)
    with pytest.raises(ValueError, match="width 24"):
        lens.read(vlm.forward_with_cache(ids)[0], 1)  # decoder residuals
    with pytest.raises(TypeError, match="CogniVisionModel"):
        VLens(build("qwen3"))
    with pytest.raises(ValueError, match="cannot join a LensSuite"):
        LensSuite(vlm, ["logit", "v"])
    with pytest.raises(ValueError, match="cannot join a LensSuite"):
        LensSuite(vlm, [lens])
    with pytest.raises(ValueError, match="distinct names"):
        ExperimentConfig(model={"name": "x"}, lenses=["v"])


def test_checkpoint_round_trip_and_model_mismatch(vlm, tmp_path):
    lens = fitted(vlm, layer_range=(0, 1)).fit_reference([vision_example("qwen3_vl", 5)])
    lens.save(tmp_path / "v.safetensors")
    loaded = VLens(vlm).load(tmp_path / "v.safetensors")
    assert loaded.config == lens.config and loaded.fit_info == lens.fit_info and loaded.fitted_layers == [0, 1]
    assert torch.equal(loaded.jacobians[1], lens.jacobians[1])
    assert torch.equal(loaded.reference[1], lens.reference[1])
    with pytest.raises(ValueError, match="does not match"):
        VLens(build_vision("llava")).load(tmp_path / "v.safetensors")


def test_decoder_lenses_read_inputs_with_images(vlm):
    example = vision_example("qwen3_vl")
    result = LensSuite(vlm, ["logit"]).analyze(example, top_k=3)
    assert result.layers[2]["logit"].indices.shape == (1, 13, 3)
    other = dict(example, pixel_values=vision_example("qwen3_vl", 9)["pixel_values"])
    assert not torch.equal(vlm.forward_with_cache(example)[2], vlm.forward_with_cache(other)[2])


def test_image_question_and_answer_go_through_the_processor(vlm):
    seen = []

    class Processor:
        chat_template = "stub"

        def apply_chat_template(self, messages, **kwargs):
            seen.append((messages, kwargs))
            return vision_example("qwen3_vl")

    model = CogniVisionModel(vlm.model, Processor(), name=vlm.name)
    encoded = model.encode({"image": "picture", "question": "What?", "answer": "A dog."})
    assert torch.equal(encoded["input_ids"], vision_example("qwen3_vl")["input_ids"])
    messages, kwargs = seen[0]
    assert [m["role"] for m in messages] == ["user", "assistant"] and not kwargs["add_generation_prompt"]
    assert messages[0]["content"][0] == {"type": "image", "image": "picture"}
    model.encode({"image": "picture"})
    assert len(seen[1][0]) == 1 and seen[1][1]["add_generation_prompt"]
    with pytest.raises(ValueError, match="chat template"):
        vlm.encode({"image": "picture"})
