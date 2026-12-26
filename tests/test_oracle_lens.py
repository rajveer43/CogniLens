import pytest
import torch

from cognilens.lenses.base import NotFittedError
from cognilens.lenses.oracle_lens import OracleLens, OracleLensConfig
from cognilens.lenses.oracle_lens.training import matching_pursuit, refit

TINY = dict(layer=1, max_phrase_length=4, dictionary_lengths=(2, 4), dictionary_positions=60, num_phrases=3,
            teacher_phrases=4, reconstructor_steps=60, oracle_steps=25, batch_size=8, learning_rate=3e-3)


@pytest.fixture
def corpus():
    return list(torch.randint(3, 64, (8, 1, 24), generator=torch.Generator().manual_seed(2)))


def test_matching_pursuit_recovers_a_sparse_nonnegative_mix():
    atoms = torch.nn.functional.normalize(torch.randn(40, 32, generator=torch.Generator().manual_seed(0)), dim=-1)
    target = 3 * atoms[4] + 2 * atoms[17]
    chosen, coefficients, explained = matching_pursuit(atoms, target, 2, torch.ones(40, dtype=torch.bool))
    assert sorted(chosen) == [4, 17] and explained > 0.999 and (coefficients >= 0).all()
    allowed = torch.ones(40, dtype=torch.bool)
    allowed[4] = False
    assert 4 not in matching_pursuit(atoms, target, 5, allowed)[0]
    assert refit(atoms[:1], -atoms[0])[1] == pytest.approx(0, abs=1e-6)  # negative use is not allowed


def test_lightweight_fit_trains_and_round_trips(qwen, corpus, tmp_path):
    before = {k: v.clone() for k, v in qwen.model.state_dict().items()}
    lens = OracleLens(qwen, OracleLensConfig(**TINY)).fit(corpus)
    assert all(torch.equal(before[k], v) for k, v in qwen.model.state_dict().items())  # subject untouched
    info = lens.fit_info
    assert info["follows_published_stages"] is False and info["rl_reward"] is None
    assert info["reconstructor_loss"]["last"] < info["reconstructor_loss"]["first"]
    assert info["oracle_loss"]["last"] < info["oracle_loss"]["first"]
    held_out = info["held_out"]
    assert info["beats_shuffled_control"] == (held_out["explained_variance"] > held_out["shuffled_control"])

    hidden = qwen.capture_activations(corpus[0], [1])[1][:, :3]
    out = lens.read(hidden, 1, top_k=3)
    assert out.scores.shape == (1, 3, 3) and out.extra["mode"] == "lightweight"
    lens.save(tmp_path / "o.safetensors")
    again = OracleLens(qwen).load(tmp_path / "o.safetensors").read(hidden, 1, top_k=3)
    assert again.labels == out.labels and torch.allclose(again.scores, out.scores, equal_nan=True)
    with pytest.raises(NotFittedError):
        lens.read(hidden, 0)


def test_full_mode_runs_reinforcement_learning(qwen, corpus):
    small = TINY | dict(reconstructor_steps=5, oracle_steps=3, rl_steps=2, batch_size=2)
    info = OracleLens(qwen, OracleLensConfig(**small, mode="full")).fit(corpus).fit_info
    assert info["follows_published_stages"] and info["rl_reward"]["steps"] == 2


def test_config_and_corpus_validation(qwen, corpus):
    with pytest.raises(ValueError, match="cannot exceed max_phrase_length"):
        OracleLensConfig(layer=1, max_phrase_length=4)
    with pytest.raises(ValueError, match="at least 4 documents"):
        OracleLens(qwen, OracleLensConfig(**TINY)).fit(corpus[:3])
