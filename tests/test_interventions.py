import pytest
import torch

from cognilens.interventions import (
    CausalIntervention,
    ablate,
    inject,
    norm_matched,
    patch,
    recovery_ratio,
    restoration_experiment,
    sham,
)


@pytest.fixture
def vectors():
    return torch.randn(2, 32, generator=torch.Generator().manual_seed(4)) * 7  # neither unit nor orthogonal


def test_ablation_removes_the_whole_span_and_nothing_else(vectors):
    hidden = torch.randn(1, 5, 32)
    out = ablate(vectors)(hidden)
    assert (out @ vectors.T).abs().max() < 1e-4
    removed = hidden - out
    assert (removed * out).sum(-1).abs().max() < 1e-4  # what is left is orthogonal to what was removed
    v = vectors[0] / vectors[0].norm()
    assert torch.allclose(ablate(vectors[0])(hidden), hidden - (hidden @ v)[..., None] * v, atol=1e-5)
    with pytest.raises(ValueError, match="non-zero"):
        ablate(torch.zeros(32))


def test_controls(vectors):
    hidden = torch.randn(1, 5, 32)
    real = (hidden - ablate(vectors)(hidden)).norm(dim=-1)
    change = hidden - norm_matched(vectors, 0)(hidden)
    assert torch.allclose(change.norm(dim=-1), real, atol=1e-4)
    assert (change @ vectors.T).abs().max() < 1e-4


def test_sham_is_exact_and_unselected_positions_are_untouched(qwen, ids, vectors):
    engine, one = CausalIntervention(qwen), ids[:1]
    base, logits = engine.run(one, answer=5)
    assert torch.equal(engine.run(one, 5, {1: sham()}, condition="sham")[1], logits)
    out, _ = engine.run(one, 5, {1: ablate(vectors)}, positions=[4], baseline_logits=logits, condition="ablated")
    assert out.kl_from_baseline > 0 and out.edit_norm[1] > 0 and out.evidence == "causal"
    with pytest.raises(ValueError, match="one prompt"):
        engine.run(ids, 5)


def test_full_patch_reproduces_the_source(qwen, ids):
    engine = CausalIntervention(qwen)
    source, target = ids[:1], ids[1:]
    _, expected = engine.run(source, 5)
    patched = engine.run(target, 5, {1: patch(engine.residuals(source, [1])[1])})[1]
    assert torch.allclose(patched, expected, atol=1e-5)
    with pytest.raises(ValueError, match="equal token length"):
        engine.run(target, 5, {1: patch(engine.residuals(source[:, :6], [1])[1])})


def test_feature_patch_changes_only_the_feature(vectors):
    hidden, source = torch.randn(1, 3, 32), torch.randn(1, 3, 32)
    out = patch(source, vectors)(hidden)
    assert torch.allclose(out @ vectors.T, source @ vectors.T, atol=1e-4)
    assert torch.allclose(ablate(vectors)(out), ablate(vectors)(hidden), atol=1e-4)


def test_injection_strength_is_relative(vectors):
    hidden = torch.randn(1, 3, 32)
    change = inject(vectors[0], 0.5)(hidden) - hidden
    assert torch.allclose(change.norm(dim=-1), 0.5 * hidden.norm(dim=-1), atol=1e-5)


def test_restoration_with_all_directions_recovers_the_baseline(qwen, ids):
    out = restoration_experiment(CausalIntervention(qwen), ids[:1], 5, torch.eye(32), 0, 1, source=ids[1:])
    assert set(out) == {"baseline", "ablated", "restored", "patched"}
    assert out["restored"].answer_logprob == pytest.approx(out["baseline"].answer_logprob, abs=1e-4)
    assert recovery_ratio(-1.0, -3.0, -2.0) == 0.5
    assert recovery_ratio(-1.0, -1.01, -1.0) is None
