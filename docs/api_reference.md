# API overview

This page lists the entry points. [API details](api_details.md) has the signatures and docstrings.

## Models

- `CogniModel.from_pretrained(name, backend="transformers", torch_dtype=..., device_map=..., load_in_4bit=...)`
- `CogniModel(hf_model, tokenizer)` wraps a model you already loaded
- Structure: `get_layers`, `get_num_layers`, `get_hidden_size`, `get_tokenizer`, `get_embeddings`, `get_unembedding`,
  `get_final_norm`, `get_residual_stream(layer)`, `spec`
- Computation: `forward`, `forward_with_cache`, `capture_activations`, `unembed`, `verify`

## Activations

- `collect_activations(model, texts, layers, batch_size, cache_dir)` yields an `ActivationCache` per batch
- `cognilens.utils.memory`: `available_bytes`, `activation_bytes`, `batch_size_for`

## Lenses

- `LensSuite(model, lenses, configs)`: `fit`, `status`, `analyze`, `suite["j"]`
- Every lens: `fit`, `read`, `directions`, `concept_direction`, `save`, `load`, `is_fitted`, `fitted_layers`, `fit_info`
- `OracleLens`: also `decode`, `evaluate`, `phrase_directions`
- `LabelledPrompt.from_concepts(tokenizer, prompt, concepts, group)` for J++
- `TemplateVocabulary.from_jsonl(path)`, `TemplateVocabulary.starter()`

## Interventions

- `CausalIntervention(model).run(prompt, answer_id, edits, positions=...)`
- `ablate`, `patch`, `inject`, `norm_matched`, `random_ablation`, `sham`, `restoration_experiment`, `recovery_ratio`

## Benchmarks and experiments

- `CogniBench.create`, `.filter`, `.to_jsonl`, `.to_csv`, `.from_jsonl`; `register_template`
- `ComparativeExperiment(model, lenses, benchmark, interventions, output_dir, analysis).run(...)`
- `ExperimentResults`: `load`, `save`, `records`, `statistics`, `plot`, `generate_report`
- `ExperimentConfig.from_yaml(path)`
- `cognilens.analysis.statistics`, `cognilens.analysis.similarity`, `cognilens.benchmarks.metrics`

## Command line

`cognilens model inspect`, `benchmark generate`, `lens fit`, `analyze`, `experiment run`, `experiment resume`,
`report generate`, `leaderboard run`, `leaderboard validate`, `leaderboard build`. Add `--help` to any of them, or `--debug` before the command for a traceback.
