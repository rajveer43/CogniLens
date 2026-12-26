# Quickstart

This example downloads SmolLM2-135M, a small language model. It needs internet access for the initial download. From the repository root, run

```bash
python examples/quickstart.py
```

The following is the script from `examples/quickstart.py`. Run it as a file because it reads `corpus.txt` relative to the script.

```python title="examples/quickstart.py"
from pathlib import Path

from cognilens import CogniModel, LensSuite
from cognilens.lenses.j_lens.config import JLensConfig

model = CogniModel.from_pretrained("HuggingFaceTB/SmolLM2-135M", torch_dtype="float32")
suite = LensSuite(model, ["logit", "j"], configs={"j": JLensConfig(max_length=48, rows_per_pass=48)})
# Two short documents keep this quick. The J-Lens paper uses 1000 documents of 128 tokens.
suite.fit((Path(__file__).parent / "corpus.txt").read_text().splitlines()[:2], layers=[18, 24])

result = suite.analyze("The capital city of the country famous for the Eiffel Tower is", layers=[18, 24],
                       positions=[-1], top_k=5)
for layer, readouts in result.layers.items():
    for name, readout in readouts.items():
        print(layer, name, readout.labels[0][0])
```

The script prints the five highest-ranked tokens for each layer and lens. A token is a piece of text the model processes. The exact readout can vary with the model revision and environment.

The **Logit Lens** reads the activation using the model's output mapping and needs no fitting. The **J-Lens** first learns a mapping from example text. Two short documents make this demonstration manageable, but they are too few for a research-quality fit.

In the script, `positions=[-1]` selects the last token. `layers=[18, 24]` selects the decoder blocks to inspect. Layer numbers start at 0.

This example demonstrates the API on one prompt. For an evaluation, use separate fitting and test text and compare results across many prompts.

## Next steps

- Choose a lens in [Lens methods](lens_methods.md).
- Test whether a direction matters with [Causal interventions](causal_interventions.md).
- Read [Scientific limitations](scientific_limitations.md) before drawing conclusions.
