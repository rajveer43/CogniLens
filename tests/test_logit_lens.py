import torch

from cognilens.lenses.logit import LogitLens


def test_last_layer_equals_model_output(any_model, ids):
    cache = any_model.forward_with_cache(ids)
    out = LogitLens(any_model).read(cache[2], 2, top_k=5)
    probs = cache.logits.float().softmax(-1)
    assert out.indices.shape == (2, 12, 5)
    assert torch.allclose(out.scores, probs.topk(5).values.cpu(), atol=1e-5)
    assert torch.allclose(out.entropy, -(probs * probs.log()).sum(-1).cpu(), atol=1e-4)
