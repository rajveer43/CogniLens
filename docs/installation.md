# Installation

CogniLens requires Python 3.10 or later and PyTorch 2.2 or later. PyTorch is installed as a dependency if needed.

## Install from GitHub

In a terminal, run

```bash
pip install git+https://github.com/rajveer43/CogniLens
```

## Install a local checkout

Use a local checkout if you want to run the repository's examples or contribute to the package.

```bash
git clone https://github.com/rajveer43/CogniLens
cd CogniLens
pip install -e ".[dev]"
```

The `-e` flag installs the checkout in editable mode. Changes to the Python source are then available without reinstalling.

## Optional dependencies

Add an extra to the install command, for example `pip install ".[visualization]"` from the checkout.

| Extra | When to use it |
| --- | --- |
| `quantization` | For the 4-bit loader. Installs bitsandbytes and accelerate. |
| `unsloth` | For the Unsloth backend. |
| `visualization` | For interactive plots with Plotly. |
| `vision` | For vision-language models. Installs the image processors' dependencies. |
| `dev` | For tests, linting, builds and notebook development. |

On Kaggle and Colab, keep the preinstalled PyTorch version where possible. The `device_map="auto"` option needs accelerate. Without a device map, CogniLens tries CUDA, then Apple's MPS, then the CPU.

Next, follow the [quickstart](quickstart.md).
