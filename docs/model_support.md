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

## Quantized models

Quantization stores model weights at lower precision to reduce memory use. Ablation, patching and the Logit Lens only need forward passes. Jacobian fits also need gradients
through the quantized layers. The Oracle Lens needs an unquantized model because it fine-tunes copies. None of this has
been tested on real quantized weights.

## Custom backends

Register your own loader with `register_backend(name, loader)`; it returns a `CogniModel`.
