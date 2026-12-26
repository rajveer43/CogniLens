import pytest
import torch

from cognilens.activations import ActivationCache, edit_residuals, resolve_layers


def test_residuals_match_hidden_states(any_model, ids):
    cache = any_model.forward_with_cache(ids)
    # use_cache=False as in the adapter: GPT-2's KV-cache path differs by ~1e-9 float noise.
    hidden = any_model.model(**any_model.encode(ids), use_cache=False, output_hidden_states=True).hidden_states
    # hidden_states[-1] is already normalised by HF, so compare the blocks before it.
    for layer in range(any_model.get_num_layers() - 1):
        assert torch.equal(cache[layer], hidden[layer + 1])


def test_layer_selection():
    assert resolve_layers("all", 3) == [0, 1, 2]
    assert resolve_layers([-1, 0, 2], 3) == [0, 2]
    for bad in ([3], [], "first"):
        with pytest.raises(ValueError):
            resolve_layers(bad, 3)


def test_edit_touches_only_its_layer_and_position(qwen, ids):
    clean = qwen.forward_with_cache(ids)

    def zero_position_five(hidden):
        hidden = hidden.clone()
        hidden[:, 5] = 0
        return hidden

    with edit_residuals(qwen.get_layers(), {1: zero_position_five}):
        edited = qwen.forward_with_cache(ids)
    assert torch.equal(edited[0], clean[0])
    assert torch.equal(edited[2][:, :5], clean[2][:, :5])  # causal: earlier positions unchanged
    assert not torch.allclose(edited[2][:, 5:], clean[2][:, 5:])
    assert torch.equal(qwen.forward_with_cache(ids).logits, clean.logits)  # hooks removed


def test_cache_round_trip(qwen, ids, tmp_path):
    cache = qwen.capture_activations(ids, layers=[0, 2])
    cache.save(tmp_path / "a.safetensors")
    loaded = ActivationCache.load(tmp_path / "a.safetensors")
    assert loaded.layers == [0, 2] and loaded.logits is None and loaded.metadata == cache.metadata
    assert torch.equal(loaded[2], cache[2])
    with pytest.raises(KeyError, match="captured layers"):
        loaded[1]
