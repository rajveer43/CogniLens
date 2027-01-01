<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rajveer43/CogniLens/main/assets/logo/logo-dark.png">
    <img src="https://raw.githubusercontent.com/rajveer43/CogniLens/main/assets/logo/logo-light.png" width="600" alt="CogniLens. Exploring the Hidden Mechanics of Intelligence.">
  </picture>
</h1>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25653893"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25653893.svg" alt="DOI"></a>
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

CogniLens is an open-source Python framework for exploring how language and vision-language models represent information. It offers seven **lenses** that turn internal model values into readable tokens or phrases. Six read a language model as it processes text, and the seventh reads what a vision encoder makes of an image.

You can compare readouts across layers and test whether changing an internal direction affects the model's answer. A readout alone does not show that the model uses the information.

> CogniLens studies model computation. Its results do not establish consciousness or feelings. See [Scientific limitations](docs/scientific_limitations.md).

## Get started

CogniLens requires Python 3.10 or later and PyTorch 2.2 or later. Install from GitHub

```bash
pip install git+https://github.com/rajveer43/CogniLens
```

To run the repository examples or develop locally, clone the repository and install it in editable mode

```bash
git clone https://github.com/rajveer43/CogniLens
cd CogniLens
pip install -e ".[dev]"
python examples/quickstart.py
```

The quickstart downloads SmolLM2-135M on first use. It compares the Logit Lens and J-Lens on one prompt. The J-Lens needs fitting text, while the Logit Lens works without fitting.

## Read a prompt in Python

From the repository root, this example uses the same short corpus as the quickstart script

```python
from pathlib import Path

from cognilens import CogniModel, LensSuite
from cognilens.lenses.j_lens.config import JLensConfig

model = CogniModel.from_pretrained("HuggingFaceTB/SmolLM2-135M", torch_dtype="float32")
suite = LensSuite(model, ["logit", "j"], configs={"j": JLensConfig(max_length=48, rows_per_pass=48)})
corpus = Path("examples/corpus.txt").read_text().splitlines()[:2]
suite.fit(corpus, layers=[18, 24])

result = suite.analyze(
    "The capital city of the country famous for the Eiffel Tower is",
    layers=[18, 24],
    positions=[-1],
    top_k=5,
)
for layer, readouts in result.layers.items():
    for name, readout in readouts.items():
        print(layer, name, readout.labels[0][0])
```

A token is a piece of text processed by the model. Here, `positions=[-1]` selects the last token. The two fitting documents keep the demonstration small. Use more representative text and separate evaluation prompts for a study.

See the [quickstart](docs/quickstart.md) and [tutorials](docs/tutorials.md) for more examples.

## Choose a lens

| Lens | What it reads | What fitting needs |
| --- | --- | --- |
| Logit (`logit`) | Token scores from the model's own output mapping | Nothing |
| J (`j`) | Tokens the activation may contribute to producing, using an averaged Jacobian | Text |
| R (`r`) | Similar token readouts using relevance propagation | Text |
| J++ (`jpp`) | Readouts from weighted maps for groups of activations | Text and labelled prompts |
| Template (`template`) | Phrases from a fixed vocabulary | Contexts for each phrase |
| Oracle (`oracle`) | Free-form phrases | Text and two fine-tuned model copies |
| V (`v`) | Token readouts from a vision encoder's layers | A vision-language model, and images with a question and answer |

A Jacobian describes how changes in one set of values affect another. The [lens methods guide](docs/lens_methods.md) explains the assumptions, implementation checks and costs of each method.

V-Lens reads the vision encoder, not the decoder, so it is used on its own rather than in a `LensSuite` or a comparative study, and it has no built-in intervention yet. Load the model with `CogniVisionModel`, as in [the V-Lens example](examples/v_lens_example.py).

## Test an effect

A causal intervention changes an activation and measures how the model's output responds. Compare the result with a control of similar size to help judge whether the change is specific to the direction you selected.

See [Causal interventions](docs/causal_interventions.md) for the available edits and controls, and [the ablation example](examples/causal_ablation.py) for a worked example.

## Run a comparative study

CogniBench provides synthetic prompts for six task families and an automatic-processing control. A comparative experiment can evaluate lenses on the same prompts and save results in a directory that supports resuming a run.

See [Comparative studies](docs/comparative_studies.md) for fitting checkpoints, configuring a run and reading the report. The [benchmark guide](docs/benchmarks.md) explains the tasks and splits. The [leaderboard](docs/leaderboard.md) describes the separate model and lens tracks and how to submit results.

## Models, hardware and limitations

Tests cover small, randomly initialized versions of Qwen3, Llama, Mistral, Gemma 2, Gemma 3, Phi, Phi-3, GPT-NeoX and GPT-2. CogniLens locates components of other decoder-only models by structure. Use `model.verify()` to check the model's output mapping. For vision-language models, tests cover small, randomly initialized versions of Qwen3-VL, LLaVA, SmolVLM and Gemma 3.

CogniLens can run on CUDA, Apple Silicon or CPU. Jacobian fitting can use substantial memory and compute. The Oracle Lens holds two additional full-precision model copies.

Development runs used SmolLM2-135M, and V-Lens was run on SmolVLM-256M, where its readouts were weak. The V-Lens paper's results have not been reproduced. Larger models, CUDA, Unsloth and bitsandbytes loading have not been tested in those runs. The Oracle Lens has not been trained to a useful level here. R and J++ do not support mixture-of-experts blocks.

See [Model support](docs/model_support.md) and [Scientific limitations](docs/scientific_limitations.md) before choosing a setup or interpreting results.

## Optional dependencies

From a local checkout, install an extra with `pip install -e ".[visualization]"`, substituting the extra you need.

| Extra | Purpose |
| --- | --- |
| `quantization` | 4-bit loading with bitsandbytes and accelerate |
| `unsloth` | Unsloth backend |
| `visualization` | Interactive plots with Plotly |
| `vision` | Image processors for vision-language models |
| `dev` | Tests, linting, builds and notebooks |
| `all` | Quantization, Unsloth, visualization and vision dependencies |

## Documentation

- [Documentation home](docs/index.md)
- [Installation](docs/installation.md)
- [Frequently asked questions](docs/faq.md)
- [API overview](docs/api_reference.md)

## Cite

Use [CITATION.cff](CITATION.cff) to cite CogniLens. Also cite the methods you use

- J, Template and Oracle lenses — Gurnee et al., *Verbalizable Representations Form a Global Workspace in Language Models*, 2026.
- J++ Lens — Ayonrinde and Lindsey, *J++ Lens: Jacobian Filtering Enables More Faithful Workspace Lenses*, 2026.
- R-Lens — Blank and Bhatia, 2026, using RelP (arXiv:2508.21258).
- V-Lens — Huang and Wang, *Probing the "Conscious" Mind: Selective Access and Global Workspace in Vision-Language Models*, 2026 (arXiv:2611.26590).

## Contribute

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidance. CogniLens is licensed under Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
