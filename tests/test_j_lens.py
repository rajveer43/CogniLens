import pytest
import torch

from cognilens.activations.hooks import edit_residuals, record_residuals
from cognilens.lenses.base import NotFittedError
from cognilens.lenses.j_lens import JLens
from cognilens.lenses.j_lens.config import JLensConfig

CFG = dict(skip_first=2, rows_per_pass=5)


def brute_force(model, ids, layer, skip):
    """The definition, from the full position-by-position Jacobian."""
    start = model.forward_with_cache(ids)[layer]

    def run(h):
        with edit_residuals(model.get_layers(), {layer: lambda _: h}), \
                record_residuals(model.get_layers(), [2], detach=False) as store:
            model.model(input_ids=ids, use_cache=False)
        return store[2][0]

    full = torch.autograd.functional.jacobian(run, start)[:, :, 0]  # [t, out, s, in]
    keep = slice(skip, ids.shape[1] - 1)
    return full[keep][:, :, keep].sum(0).mean(1)


def test_matches_brute_force(any_model, ids):
    lens = JLens(any_model, JLensConfig(**CFG)).fit([ids[:1], ids[1:]])
    for layer in (0, 1):
        expected = (brute_force(any_model, ids[:1], layer, 2) + brute_force(any_model, ids[1:], layer, 2)) / 2
        assert torch.allclose(lens.jacobians[layer], expected, atol=1e-5)


def test_full_rank_approximation_is_exact_and_error_falls_with_rank(qwen, ids):
    exact = JLens(qwen, JLensConfig(**CFG)).fit([ids[:1]]).jacobians[0]

    def error(rank):
        lens = JLens(qwen, JLensConfig(**CFG, mode="low_rank", rank=rank)).fit([ids[:1]])
        assert "randomized" in lens.fit_info["approximation"]
        return (lens.jacobians[0] - exact).norm() / exact.norm()

    assert error(32) < 1e-4
    assert error(32) < error(16) < error(4)


def test_unfitted_and_uncovered_layers_raise(qwen, ids, tmp_path):
    lens, hidden = JLens(qwen, JLensConfig(**CFG)), qwen.forward_with_cache(ids)[0]
    with pytest.raises(NotFittedError):
        lens.read(hidden, 0)
    with pytest.raises(NotFittedError):
        lens.save(tmp_path / "x.safetensors")
    lens.fit([ids[:1]], layers=[1])
    with pytest.raises(NotFittedError, match="covers layers"):
        lens.read(hidden, 0)
    with pytest.raises(ValueError, match="before the target"):
        lens.fit([ids[:1]], layers=[2])
    with pytest.raises(ValueError, match="No calibration prompt"):
        JLens(qwen).fit([ids[:1]])


def test_checkpoint_round_trip_and_model_mismatch(qwen, ids, tmp_path):
    from conftest import build
    lens = JLens(qwen, JLensConfig(**CFG)).fit([ids[:1]])
    lens.save(tmp_path / "j.safetensors")
    loaded = JLens(qwen).load(tmp_path / "j.safetensors")
    assert loaded.config == lens.config and loaded.fit_info == lens.fit_info
    assert torch.equal(loaded.jacobians[1], lens.jacobians[1])
    with pytest.raises(ValueError, match="does not match"):
        JLens(build("llama")).load(tmp_path / "j.safetensors")
