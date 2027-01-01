# API overview

Use this page to find the main Python classes and commands. [API details](api_details.md) provides signatures and docstrings. If you are new to the package, start with the [quickstart](quickstart.md).

## Models

`CogniModel` wraps a language model and provides access to its layers and outputs.

- `CogniModel.from_pretrained(name, backend="transformers", torch_dtype=..., device_map=..., load_in_4bit=...)`
- `CogniModel(hf_model, tokenizer)` wraps a model you already loaded
- Structure: `get_layers`, `get_num_layers`, `get_hidden_size`, `get_tokenizer`, `get_embeddings`, `get_unembedding`,
  `get_final_norm`, `get_residual_stream(layer)`, `spec`
- Computation: `forward`, `forward_with_cache`, `capture_activations`, `unembed`, `verify`

`CogniVisionModel` is the adapter for vision-language models.

- `CogniVisionModel.from_pretrained(name, ...)`, or `CogniVisionModel(hf_model, processor)`
- `capture_vision(inputs, layers)`, `get_vision_layers`, `get_num_vision_layers`, `get_vision_hidden_size`

## Activations

Use activation collection to save intermediate model values in batches.

- `collect_activations(model, texts, layers, batch_size, cache_dir)` yields an `ActivationCache` per batch
- `cognilens.utils.memory`: `available_bytes`, `activation_bytes`, `batch_size_for`

## Lenses

`LensSuite` coordinates fitting and reading multiple lenses. A checkpoint stores a fitted lens for later use.

- `LensSuite(model, lenses, configs)`: `fit`, `status`, `analyze`, `suite["j"]`
- Every lens: `fit`, `read`, `directions`, `concept_direction`, `save`, `load`, `is_fitted`, `fitted_layers`, `fit_info`
- `OracleLens`: also `decode`, `evaluate`, `phrase_directions`
- `VLens`: reads vision encoder states, outside `LensSuite`; also `fit_reference`
- `LabelledPrompt.from_concepts(tokenizer, prompt, concepts, group)` for J++
- `TemplateVocabulary.from_jsonl(path)`, `TemplateVocabulary.starter()`

## Interventions

Interventions edit activations and measure changes in the model output.

- `CausalIntervention(model).run(prompt, answer_id, edits, positions=...)`
- `ablate`, `patch`, `inject`, `norm_matched`, `random_ablation`, `sham`, `restoration_experiment`, `recovery_ratio`

## Benchmarks and experiments

CogniBench supplies evaluation prompts. Comparative experiments coordinate evaluation and reporting.

- `CogniBench.create`, `.filter`, `.to_jsonl`, `.to_csv`, `.from_jsonl`; `register_template`
- `ComparativeExperiment(model, lenses, benchmark, interventions, output_dir, analysis).run(...)`
- `ExperimentResults`: `load`, `save`, `records`, `statistics`, `plot`, `generate_report`
- `ExperimentConfig.from_yaml(path)`
- `cognilens.analysis.statistics`, `cognilens.analysis.similarity`, `cognilens.benchmarks.metrics`

## Command line

`cognilens model inspect`, `benchmark generate`, `lens fit`, `analyze`, `experiment run`, `experiment resume`,
`report generate`, `leaderboard run`, `leaderboard validate`, `leaderboard build`. Add `--help` to any of them, or `--debug` before the command for a traceback.
