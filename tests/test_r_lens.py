import pytest
import torch
from conftest import build

from cognilens.lenses.j_lens import JLens
from cognilens.lenses.j_lens.config import JLensConfig
from cognilens.lenses.r_lens import RLens
from cognilens.lenses.r_lens.config import RLensConfig
from cognilens.lenses.r_lens.relevance import UnsupportedRelevanceError, relevance_graph

CFG = dict(skip_first=2, rows_per_pass=8)


def test_forward_is_unchanged_and_patches_are_removed(any_model, ids):
    clean = any_model.forward_with_cache(ids).logits
    with relevance_graph(any_model) as report:
        patched = any_model.forward_with_cache(ids).logits
    assert torch.allclose(clean, patched, atol=1e-5)
    assert len(report.mlp_rule) == 3 and report.ln_rule
    assert not any("forward" in m.__dict__ for m in any_model.model.modules())


def test_differs_from_gradients_and_rules_off_recovers_them(qwen, ids):
    plain = JLens(qwen, JLensConfig(**CFG)).fit([ids[:1]]).jacobians[0]
    relevance = RLens(qwen, RLensConfig(**CFG)).fit([ids[:1]])
    assert relevance.fit_info["relevance"]["published_rules_only"]
    assert not torch.allclose(relevance.jacobians[0], plain, atol=1e-3)
    off = RLens(qwen, RLensConfig(**CFG, ln_rule=False, identity_rule=False, half_rule=False)).fit([ids[:1]])
    assert torch.allclose(off.jacobians[0], plain, atol=1e-6)


def test_extensions_are_reported_and_can_be_refused(ids):
    model = build("gpt2")
    assert not RLens(model, RLensConfig(**CFG)).fit([ids[:1]]).fit_info["relevance"]["published_rules_only"]
    with pytest.raises(UnsupportedRelevanceError, match="Outside the published"):
        RLens(model, RLensConfig(**CFG, allow_extensions=False)).fit([ids[:1]])


def test_unknown_activation_raises(qwen):
    qwen.get_layers()[0].mlp.act_fn = torch.nn.ReLU()
    with pytest.raises(UnsupportedRelevanceError, match="No identity rule"), relevance_graph(qwen):
        pass
