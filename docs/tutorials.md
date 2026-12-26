# Tutorials

The notebooks use SmolLM2-135M and small settings to demonstrate the workflow. Their short fits are not large enough to support research conclusions.

## Notebooks

| Notebook | What you will do |
| --- | --- |
| [01_quickstart](https://github.com/rajveer43/CogniLens/blob/main/notebooks/01_quickstart.ipynb) | Load a model and read a prompt. |
| [02_activation_analysis](https://github.com/rajveer43/CogniLens/blob/main/notebooks/02_activation_analysis.ipynb) | Capture activations and plot their size. |
| [03_six_lens_comparison](https://github.com/rajveer43/CogniLens/blob/main/notebooks/03_six_lens_comparison.ipynb) | Fit the six lenses at a small scale. |
| [04_causal_ablation](https://github.com/rajveer43/CogniLens/blob/main/notebooks/04_causal_ablation.ipynb) | Remove a direction and compare with a control. |
| [05_global_workspace_experiment](https://github.com/rajveer43/CogniLens/blob/main/notebooks/05_global_workspace_experiment.ipynb) | Run a benchmark and interventions, then generate a report. |

## Scripts

The scripts live in `examples/` in the repository.

- [all_six_lenses.py](https://github.com/rajveer43/CogniLens/blob/main/examples/all_six_lenses.py) fits and compares all six lenses.
- [causal_ablation.py](https://github.com/rajveer43/CogniLens/blob/main/examples/causal_ablation.py) demonstrates an ablation and its controls.
- [comparative_study.py](https://github.com/rajveer43/CogniLens/blob/main/examples/comparative_study.py) runs a workflow that ends in an HTML report.
- [qwen3_4b.py](https://github.com/rajveer43/CogniLens/blob/main/examples/qwen3_4b.py) shows a half-precision Qwen3-4B setup. The example is untested.
- [llama_example.py](https://github.com/rajveer43/CogniLens/blob/main/examples/llama_example.py) shows a Llama 3.2 3B setup. The model requires access approval and the example is untested.

For the smallest starting point, see the [quickstart](quickstart.md).
