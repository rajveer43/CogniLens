# Installation

CogniLens needs Python 3.10 or later and PyTorch 2.2 or later.

```bash
git clone <repository> && cd CogniLens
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
