import pytest
import torch
from torch import nn

from cognilens import CogniModel, UnsupportedArchitectureError


def test_discovery_and_exact_unembedding(any_model, ids):
    assert any_model.get_num_layers() == len(any_model.get_layers()) == 3
    assert any_model.get_hidden_size() == 32
    assert any_model.spec.vocab_size == 64
    assert any_model.verify(ids) < 1e-4


def test_verify_rejects_wrong_scaling(qwen, ids):
    object.__setattr__(qwen.spec, "logit_multiplier", 3.0)
    with pytest.raises(RuntimeError, match="differs from the model's logits"):
        qwen.verify(ids)


def test_unsupported_model_names_what_is_missing():
    with pytest.raises(UnsupportedArchitectureError) as err:
        CogniModel(nn.Sequential(nn.Linear(4, 4)))
    assert "a list of decoder blocks" in err.value.missing
    assert "a vocabulary output head" in err.value.missing


def test_unknown_backend_and_missing_tokenizer(qwen):
    with pytest.raises(ValueError, match="Unknown backend"):
        CogniModel.from_pretrained("x", backend="nope")
    with pytest.raises(ValueError, match="no tokenizer"):
        qwen.encode("text")


def test_half_precision_is_reported(ids):
    from conftest import build
    model = build("llama")
    model.model.to(torch.bfloat16)
    assert model.forward_with_cache(ids).metadata["dtype"] == "torch.bfloat16"
