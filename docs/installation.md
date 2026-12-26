# Installation

CogniLens needs Python 3.10 or later and PyTorch 2.2 or later.

```bash
pip install git+https://github.com/rajveer43/CogniLens
```

To work on the code, or to run the examples and notebooks:

```bash
git clone https://github.com/rajveer43/CogniLens && cd CogniLens
pip install -e ".[dev]"
```

| Extra | Adds |
| --- | --- |
| `quantization` | bitsandbytes and accelerate, for `load_in_4bit=True` |
| `unsloth` | the `backend="unsloth"` loader |
| `visualization` | Plotly, for `plot_interactive` |
| `dev` | pytest, ruff, build and notebook tools |

On Kaggle and Colab, keep the preinstalled PyTorch. `device_map="auto"` needs accelerate. Without a `device_map`,
CogniLens uses CUDA, then Apple's MPS, then the CPU.
