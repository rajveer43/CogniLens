import pytest
import torch

from cognilens.lenses.jpp_lens import JppLens, LabelledPrompt
from cognilens.lenses.jpp_lens.config import JppLensConfig
from cognilens.lenses.r_lens import RLens
from cognilens.lenses.r_lens.config import RLensConfig

BASE = dict(skip_first=2, rows_per_pass=8)
CFG = JppLensConfig(**BASE, num_experts=3, projection_dim=8, min_expert_positions=1, pass_k=3, search_steps=30)


@pytest.fixture
def corpus():
    return list(torch.randint(3, 64, (4, 1, 16), generator=torch.Generator().manual_seed(5)))


@pytest.fixture
def labelled(corpus):
    return [LabelledPrompt(ids[:, :8], ((10 + i, 20 + i),), f"g{i % 2}") for i, ids in enumerate(corpus)]


def test_pooled_experts_are_the_r_lens_and_weights_combine_them(qwen, corpus, labelled):
    lens = JppLens(qwen, CFG).fit(corpus, labelled)
    pooled = RLens(qwen, RLensConfig(**BASE)).fit(corpus)  # equal-length prompts: both averages agree
    for layer in (0, 1):
        assert torch.allclose(lens.pooled_jacobian(layer), pooled.jacobians[layer], atol=1e-5)
        combined = torch.einsum("e,eij->ij", lens.weights[layer], lens.experts[layer])
        assert torch.allclose(lens.jacobians[layer], combined)
        assert not torch.allclose(lens.jacobians[layer], pooled.jacobians[layer], atol=1e-3)
        assert lens.weights[layer].norm().item() == pytest.approx(1, abs=1e-5)
        assert sum(lens.fit_info["layers"][str(layer)]["positions_per_expert"]) == 4 * 13


def test_search_never_loses_to_its_uniform_start(qwen, corpus, labelled):
    searched = JppLens(qwen, CFG).fit(corpus, labelled).fit_info["layers"]
    unsearched = JppLens(qwen, CFG.model_copy(update={"search_steps": 0})).fit(corpus, labelled).fit_info["layers"]
    assert all(searched[k]["fitting_recall_at_k"] >= unsearched[k]["fitting_recall_at_k"] for k in searched)


def test_small_experts_fall_back_and_labels_are_required(qwen, corpus, labelled):
    lens = JppLens(qwen, CFG.model_copy(update={"min_expert_positions": 1000})).fit(corpus, labelled)
    assert all(lens.fit_info["layers"]["0"]["pooled_fallback"])
    with pytest.raises(ValueError, match="labelled"):
        JppLens(qwen, CFG).fit(corpus, [])


def test_deterministic_and_round_trip(qwen, corpus, labelled, tmp_path):
    a, b = (JppLens(qwen, CFG).fit(corpus, labelled) for _ in range(2))
    assert torch.equal(a.jacobians[0], b.jacobians[0])
    a.save(tmp_path / "jpp.safetensors")
    loaded = JppLens(qwen).load(tmp_path / "jpp.safetensors")
    assert torch.equal(loaded.jacobians[1], a.jacobians[1]) and torch.equal(loaded.experts[1], a.experts[1])
    assert loaded.fit_info == a.fit_info
