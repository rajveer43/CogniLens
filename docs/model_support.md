# Model support

CogniLens wraps decoder language models and locates their components by structure: the list of decoder blocks, the final norm beside it, the input embeddings
and the output head. It reads Gemma's logit soft-capping and the logit scales of Cohere and Granite from the config.

```python
model.verify()   # unembeds the last residual and compares it with the model's own logits
```

`verify()` raises if they differ. Experiments call it before they start. If discovery fails, the error lists what is
missing; name the parts yourself with `overrides={"layers": "...", "final_norm": "...", "unembedding": "..."}`.

The following checks used small, randomly initialized models. They do not establish support for every checkpoint in a family.

| Family | Tested (tiny random model) | R and J++ rules |
| --- | --- | --- |
| Qwen3, Llama, Mistral, Gemma 2, Gemma 3 | yes | published rules |
| Phi-3 | yes | extension: fused gate and up projection |
| Phi, GPT-2, GPT-NeoX | yes | extension: LayerNorm and plain MLP |
| Mixture-of-experts | no | not supported |

`fit_info["relevance"]` lists the modules that used an extension. Set `allow_extensions=False` to refuse them.

## Vision-language models

`CogniVisionModel` adds the vision encoder's blocks to the decoder adapter. It needs the image token id and
`vision_config.hidden_size` from the config, and finds the block list by structure; name it yourself with
`overrides={"vision_layers": "..."}`. Decoder lenses also work on inputs that contain images.

| Family | Tested (tiny random model) | Note |
| --- | --- | --- |
| Qwen3-VL | yes | All images of an input form one row of vision states |
| LLaVA (CLIP and Llama) | yes | The class token is dropped; layers after the feature layer have no effect |
| SmolVLM | yes | Each image tile is a row of vision states |
| Gemma 3 | yes | |

Video inputs have not been tested. Install the processors' dependencies with the `vision` extra.

## Quantized models

Quantization stores model weights at lower precision to reduce memory use. Ablation, patching and the Logit Lens only need forward passes. Jacobian fits also need gradients
through the quantized layers. The Oracle Lens needs an unquantized model because it fine-tunes copies. None of this has
been tested on real quantized weights.

## Custom backends

Register your own loader with `register_backend(name, loader)`; it returns a `CogniModel`.
