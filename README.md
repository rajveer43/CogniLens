<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rajveer43/CogniLens/main/assets/logo/logo-dark.png">
    <img src="https://raw.githubusercontent.com/rajveer43/CogniLens/main/assets/logo/logo-light.png" width="600" alt="CogniLens. Exploring the Hidden Mechanics of Intelligence.">
  </picture>
</h1>

<p align="center">
  <a href="https://pypi.org/project/cognilens/"><img src="https://img.shields.io/pypi/v/cognilens" alt="PyPI version"></a>
  <a href="https://cognilens.readthedocs.io/en/latest/"><img src="https://readthedocs.org/projects/cognilens/badge/?version=latest" alt="Documentation status"></a>
  <a href="https://github.com/rajveer43/CogniLens/actions/workflows/ci.yml"><img src="https://github.com/rajveer43/CogniLens/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status"></a>
  <a href="https://github.com/rajveer43/CogniLens/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10 or later"></a>
  <a href="https://github.com/rajveer43/CogniLens/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"></a>
</p>

<p align="center">
  <a href="https://rajveer43.github.io/CogniLens/">Website</a> ·
  <a href="https://cognilens.readthedocs.io/">Documentation</a>
</p>

CogniLens is an open-source, model-agnostic Python framework for studying the internal representations, information
flow, and computational mechanisms of AI models through six complementary interpretability lenses.

It reads what a language model represents at each layer, tests whether those representations matter to its output, and
compares the methods on the same data with controls and statistics.

> CogniLens measures computation. Nothing it reports shows that a model is conscious or has feelings.
> See [scientific limitations](https://github.com/rajveer43/CogniLens/blob/main/docs/scientific_limitations.md).

## Why

Global Workspace Theory holds that information becomes widely available when it enters a shared workspace. Recent work
([Gurnee et al., 2026](https://transformer-circuits.pub/2026/workspace/index.html)) finds representations in language
models with some of those functional properties. Several lenses now claim to read them, and they disagree. CogniLens
runs them side by side and separates what can be *read out* from what the model *uses*.

## Install

```bash
pip install cognilens
pip install -e ".[dev]"          # from a clone
```

Extras: `unsloth`, `quantization` (bitsandbytes), `visualization` (Plotly), `dev`, `all`. None is installed by default.

## Quickstart

```python
from cognilens import CogniModel, LensSuite

model = CogniModel.from_pretrained("Qwen/Qwen3-4B", torch_dtype="float16", device_map="auto")
suite = LensSuite(model, ["logit", "j"])
suite.fit(corpus)          # a list of texts; the Logit Lens needs no fitting
result = suite.analyze("The object is red and is behind the table.", layers=[12, 18, 24], positions=[-1])
print(result.layers[18]["j"].labels[0][0])
```

A lens that has not been fitted raises `NotFittedError`. It never returns placeholder output.

## The six lenses

| Name | Reads an activation as | Needs | Status of this implementation |
| --- | --- | --- | --- |
| `logit` | next tokens, through the model's own unembedding | nothing | exact |
| `j` | tokens it is disposed to produce, through an averaged Jacobian | text | equal to the authors' estimator in our check |
| `r` | the same, with relevance propagation for the Jacobian | text | equal to the authors' rules on Qwen3; extensions for other model types |
| `jpp` | the same, from weighted per-cluster Jacobians | text, labelled prompts | same routing and experts as the authors' code; same search objective up to rounding |
| `template` | phrases from a fixed vocabulary | contexts per phrase | published formula; bundled vocabulary is only a small example |
| `oracle` | free-form phrases | text, two fine-tuned model copies | no official code used; `lightweight` mode is an approximation |

The maths, assumptions and costs are in [docs/lens_methods.md](https://github.com/rajveer43/CogniLens/blob/main/docs/lens_methods.md).

## Causal ablation

```python
from cognilens import CausalIntervention
from cognilens.interventions import ablate, norm_matched

engine = CausalIntervention(model)
baseline, logits = engine.run(prompt, answer_id)
ablated, _ = engine.run(prompt, answer_id, {18: ablate(direction)}, baseline_logits=logits)
control, _ = engine.run(prompt, answer_id, {18: norm_matched(direction, seed=0)}, baseline_logits=logits)
```

## Comparative experiment

```python
from cognilens import ComparativeExperiment, CogniBench

experiment = ComparativeExperiment(model, suite, CogniBench.create(seed=42),
                                   ["ablation", "activation_patching", "restoration"], output_dir="results/run1")
results = experiment.run()          # run it again after an interruption and it continues
results.plot("causal_effect", save_path="causal.png")
results.generate_report().export("report.html")
```

From the command line: `cognilens lens fit`, then `cognilens experiment run configs/experiment.yaml`. See
[comparative studies](https://github.com/rajveer43/CogniLens/blob/main/docs/comparative_studies.md).

## CogniBench

A synthetic benchmark of six task families plus automatic-processing controls, with separate wordings for each split.
See [benchmarks](https://github.com/rajveer43/CogniLens/blob/main/docs/benchmarks.md).

The [leaderboard](https://rajveer43.github.io/CogniLens/leaderboard/) lists results for models and lenses. Scores are
recomputed from raw outputs, and only submissions in the
[official format](https://github.com/rajveer43/CogniLens/blob/main/docs/leaderboard.md) are accepted.

## Models and hardware

Tests cover tiny versions of Qwen3, Llama, Mistral, Gemma 2, Gemma 3, Phi, Phi-3, GPT-NeoX and GPT-2. Other decoder-only
Hugging Face models are discovered by structure and checked by `model.verify()`. See [model support](https://github.com/rajveer43/CogniLens/blob/main/docs/model_support.md).

It runs on CUDA, Apple Silicon and CPU. The Logit Lens costs one forward pass. An exact Jacobian fit costs
`hidden_size / rows_per_pass` backward passes per document. The Oracle Lens holds two extra fp32 copies of the model.

As a reference point, SmolLM2-135M on an Apple M4 took about two minutes per lens for J and R, with 12 documents and four
layers.

## Limitations

- Development runs used one small pretrained model (SmolLM2-135M). Larger models, CUDA, Unsloth and bitsandbytes
  loading have not been tested.
- The Oracle Lens has not been trained to a useful level here. It records a shuffled control and warns when it does no
  better.
- Mixture-of-experts models are not supported by the R and J++ lenses, which raise an error.

## Cite

Cite CogniLens with [CITATION.cff](https://github.com/rajveer43/CogniLens/blob/main/CITATION.cff), and the methods you use:

- J, Template and Oracle lenses: Gurnee et al., *Verbalizable Representations Form a Global Workspace in Language
  Models*, 2026.
- J++ Lens: Ayonrinde and Lindsey, *J++ Lens: Jacobian Filtering Enables More Faithful Workspace Lenses*, 2026.
- R-Lens: Blank and Bhatia, 2026, using RelP (arXiv:2508.21258).

## Contribute

See [CONTRIBUTING.md](https://github.com/rajveer43/CogniLens/blob/main/CONTRIBUTING.md). Licensed under Apache-2.0; see [NOTICE](https://github.com/rajveer43/CogniLens/blob/main/NOTICE) for the work it builds on.
