"""Tiny randomly initialised models of real architectures. Nothing is downloaded."""

import pytest
import torch
import transformers as tf

from cognilens import CogniModel, CogniVisionModel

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


@pytest.fixture(scope="session")
def word_model():
    """A tiny Qwen3 with a word-level tokenizer that covers CogniBench."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    from cognilens import CogniBench
    split = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Punctuation()])
    texts = [t for e in CogniBench.create(seed=42)
             for t in (e.prompt, e.counterpart_prompt, e.expected_answer, e.counterpart_answer)]
    words = sorted({w for t in texts for w, _ in split.pre_tokenize_str(t)})
    vocab = {w: i for i, w in enumerate(["<pad>", "<s>", "</s>", "<unk>", *words])}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = split
    tokenizer = tf.PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", bos_token="<s>",
                                           eos_token="</s>", unk_token="<unk>")
    torch.manual_seed(0)
    config = tf.Qwen3Config(**{**SMALL, "vocab_size": len(vocab)}, **KV, **HEAD)
    model = tf.AutoModelForCausalLM.from_config(config, attn_implementation="eager").float()
    return CogniModel(model, tokenizer, name="tiny-words")


# --- vision-language models ------------------------------------------------------------------
IMAGE_TOKEN = 60
TEXT = dict(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=64, pad_token_id=0, bos_token_id=1, eos_token_id=2)
VISION = dict(hidden_size=24, intermediate_size=32, num_attention_heads=4, image_size=8)


def _qwen3_vl():
    text = dict(TEXT, head_dim=8, rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                                   "mrope_section": [2, 1, 1], "mrope_interleaved": True})
    vision = dict(depth=3, hidden_size=24, intermediate_size=32, num_heads=3, out_hidden_size=32, patch_size=2,
                  spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=16,
                  deepstack_visual_indexes=[0])
    return tf.Qwen3VLConfig(text_config=text, vision_config=vision, image_token_id=IMAGE_TOKEN, video_token_id=61,
                            vision_start_token_id=62, vision_end_token_id=63)


VISION_CONFIGS = {
    "qwen3_vl": _qwen3_vl,
    # CLIP has a class token, and LLaVA reads the features before the last vision layer.
    "llava": lambda: tf.LlavaConfig(
        vision_config=tf.CLIPVisionConfig(**VISION, patch_size=4, num_hidden_layers=3),
        text_config=tf.LlamaConfig(**TEXT), image_token_index=IMAGE_TOKEN, image_seq_length=4),
    "smolvlm": lambda: tf.SmolVLMConfig(
        vision_config=dict(VISION, patch_size=2, num_hidden_layers=3), text_config=dict(TEXT, model_type="llama"),
        scale_factor=2, image_token_id=IMAGE_TOKEN),
    "gemma3": lambda: tf.Gemma3Config(
        vision_config=tf.SiglipVisionConfig(**VISION, patch_size=2, num_hidden_layers=3),
        text_config=tf.Gemma3TextConfig(**TEXT, head_dim=8), mm_tokens_per_image=4, image_token_index=IMAGE_TOKEN),
}


def build_vision(arch: str) -> CogniVisionModel:
    torch.manual_seed(0)
    model = tf.AutoModelForImageTextToText.from_config(VISION_CONFIGS[arch](), attn_implementation="eager")
    if arch == "gemma3":  # its projector starts at zero, which would cut the image off from the decoder
        projector = model.model.multi_modal_projector
        torch.nn.init.normal_(projector.mm_input_projection_weight, std=0.2)
        torch.nn.init.ones_(projector.mm_soft_emb_norm.weight)
    return CogniVisionModel(model.float(), name=f"tiny-{arch}")


def vision_example(arch: str, seed: int = 0) -> dict[str, torch.Tensor]:
    """What a processor returns for one image and a short text: four image tokens among nine text tokens."""
    generator = torch.Generator().manual_seed(seed)
    text = torch.randint(3, 50, (9,), generator=generator)
    ids = torch.cat([text[:3], torch.full((4,), IMAGE_TOKEN), text[3:]])[None]
    out = {"input_ids": ids}
    if arch == "qwen3_vl":
        out["pixel_values"] = torch.randn(16, 24, generator=generator)
        out["image_grid_thw"] = torch.tensor([[1, 4, 4]])
        out["mm_token_type_ids"] = (ids == IMAGE_TOKEN).long()
    else:
        shape = (1, 1, 3, 8, 8) if arch == "smolvlm" else (1, 3, 8, 8)
        out["pixel_values"] = torch.randn(shape, generator=generator)
    return out


@pytest.fixture(params=sorted(VISION_CONFIGS))
def vision_arch(request):
    return request.param
