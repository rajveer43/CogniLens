"""Tiny randomly initialised models of real architectures. Nothing is downloaded."""

import pytest
import torch
import transformers as tf

from cognilens import CogniModel

SMALL = dict(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=3,
             num_attention_heads=4, max_position_embeddings=64, pad_token_id=0, bos_token_id=1, eos_token_id=2)
KV = dict(num_key_value_heads=2)
HEAD = dict(head_dim=8)
CONFIGS = {
    "qwen3": lambda: tf.Qwen3Config(**SMALL, **KV, **HEAD),
    "llama": lambda: tf.LlamaConfig(**SMALL, **KV),
    "mistral": lambda: tf.MistralConfig(**SMALL, **KV),
    "gemma2": lambda: tf.Gemma2Config(**SMALL, **KV, **HEAD, final_logit_softcapping=5.0),
    "gemma3": lambda: tf.Gemma3TextConfig(**SMALL, **KV, **HEAD),
    "phi": lambda: tf.PhiConfig(**SMALL),
    "phi3": lambda: tf.Phi3Config(**SMALL, **KV),
    "gpt_neox": lambda: tf.GPTNeoXConfig(**SMALL),
    "gpt2": lambda: tf.GPT2Config(vocab_size=64, n_embd=32, n_layer=3, n_head=4, n_positions=64,
                                  bos_token_id=1, eos_token_id=2),
}


def build(arch: str) -> CogniModel:
    torch.manual_seed(0)
    model = tf.AutoModelForCausalLM.from_config(CONFIGS[arch](), attn_implementation="eager")
    return CogniModel(model.float(), name=f"tiny-{arch}")


@pytest.fixture(params=sorted(CONFIGS))
def any_model(request):
    return build(request.param)


@pytest.fixture
def qwen():
    return build("qwen3")


@pytest.fixture
def ids():
    return torch.randint(3, 64, (2, 12), generator=torch.Generator().manual_seed(1))
