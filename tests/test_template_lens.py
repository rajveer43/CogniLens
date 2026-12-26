import pytest
import torch

from cognilens.lenses.base import NotFittedError
from cognilens.lenses.template_lens import Template, TemplateLens, TemplateVocabulary
from cognilens.lenses.template_lens.config import TemplateLensConfig
from cognilens.lenses.template_lens.whitening import Moments, inverse_sqrt


@pytest.fixture
def vocabulary():
    """Phrase i's contexts all end in token 10 + i."""
    rng = torch.Generator().manual_seed(0)
    return TemplateVocabulary([
        Template(f"phrase {i}", "a" if i < 3 else "b", tuple(
            torch.cat([torch.randint(30, 64, (1, 6), generator=rng), torch.tensor([[10 + i]])], 1)
            for _ in range(12))) for i in range(6)])


def test_moments_and_formula(qwen, vocabulary):
    points = torch.randn(50, 6)
    moments = Moments(6)
    moments.update(points[:20])
    moments.update(points[20:])
    assert torch.allclose(moments.covariance.float(), torch.cov(points.T, correction=0), atol=1e-5)
    root = inverse_sqrt(moments.regularized(0.1))
    assert torch.allclose(root @ moments.regularized(0.1) @ root, torch.eye(6).double(), atol=1e-8)

    lens = TemplateLens(qwen).fit(vocabulary, layers=[1])
    finals = torch.stack([qwen.capture_activations(c, [1])[1][0, -1] for t in vocabulary.templates
                          for c in t.contexts]).double()
    cov = torch.cov(finals.T, correction=0)
    cov += 1e-2 * cov.diagonal().mean() * torch.eye(32).double()
    expected = torch.linalg.inv(cov) @ (finals[:12].mean(0) - finals.mean(0))
    assert torch.allclose(lens.templates[1][0].double(), expected, rtol=1e-3, atol=1e-3)


def test_recovers_phrase_on_new_contexts(qwen, vocabulary):
    lens = TemplateLens(qwen, TemplateLensConfig(score="cosine")).fit(vocabulary, layers=[1])
    rng = torch.Generator().manual_seed(99)
    fresh = torch.cat([torch.randint(30, 64, (6, 6), generator=rng), torch.arange(10, 16)[:, None]], 1)
    out = lens.read(qwen.capture_activations(fresh, [1])[1][:, -1:], 1, top_k=1)
    assert [row[0][0] for row in out.labels] == vocabulary.phrases
    assert out.extra["categories"][5][0] == ["b"]


def test_validation_and_round_trip(qwen, vocabulary, tmp_path):
    with pytest.raises(ValueError, match="contains the phrase"):
        Template("red", "x", ("the red",))
    with pytest.raises(NotFittedError):
        TemplateLens(qwen).read(torch.zeros(1, 1, 32), 0)
    lens = TemplateLens(qwen).fit(vocabulary, layers=[0, 2])
    lens.save(tmp_path / "t.safetensors")
    loaded = TemplateLens(qwen).load(tmp_path / "t.safetensors")
    assert loaded.phrases == lens.phrases and torch.equal(loaded.templates[2], lens.templates[2])
    assert loaded.concept_direction("Phrase 2", 0) is not None and loaded.concept_direction("other", 0) is None


def test_starter_covers_every_category():
    starter = TemplateVocabulary.starter()
    assert len(set(starter.categories)) == 9
    assert all(len(t.contexts) >= 3 for t in starter.templates)
