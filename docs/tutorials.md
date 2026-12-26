# Tutorials

The notebooks use SmolLM2-135M and small settings so they run quickly on a laptop. Their fits are too small for
research conclusions.

## Notebooks

- [01_quickstart](https://github.com/rajveer43/CogniLens/blob/main/notebooks/01_quickstart.ipynb): load a model and read a prompt
- [02_activation_analysis](https://github.com/rajveer43/CogniLens/blob/main/notebooks/02_activation_analysis.ipynb): capture activations and plot their size
- [03_six_lens_comparison](https://github.com/rajveer43/CogniLens/blob/main/notebooks/03_six_lens_comparison.ipynb): fit all six lenses at a tiny scale
- [04_causal_ablation](https://github.com/rajveer43/CogniLens/blob/main/notebooks/04_causal_ablation.ipynb): remove a direction and compare with a control
- [05_global_workspace_experiment](https://github.com/rajveer43/CogniLens/blob/main/notebooks/05_global_workspace_experiment.ipynb): run the benchmark, interventions and report

## Scripts

- [all_six_lenses.py](https://github.com/rajveer43/CogniLens/blob/main/examples/all_six_lenses.py): fit and compare all six lenses
- [causal_ablation.py](https://github.com/rajveer43/CogniLens/blob/main/examples/causal_ablation.py): one ablation with its controls
- [comparative_study.py](https://github.com/rajveer43/CogniLens/blob/main/examples/comparative_study.py): the full workflow, ending in an HTML report
- [qwen3_4b.py](https://github.com/rajveer43/CogniLens/blob/main/examples/qwen3_4b.py): load Qwen3-4B in half precision (not tested)
- [llama_example.py](https://github.com/rajveer43/CogniLens/blob/main/examples/llama_example.py): load Llama 3.2 3B, a gated model (not tested)
