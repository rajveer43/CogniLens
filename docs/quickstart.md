# Quickstart

This example downloads SmolLM2-135M, a small model that runs on a laptop. Run it from a clone of the repository:

```bash
python examples/quickstart.py
```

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

It prints the five strongest tokens for each layer and lens:

```text
18 logit ['.', ',', ' ', '\xa0', ' (']
18 j [' metropolitan', ' smog', ' internationally', ' formaldehyde', ' dysplasia']
24 logit [',', '\xa0', ' the', ' ', '.']
24 j [' Paris', ' France', ' Montreal', ' Brussels', ' Quebec']
```

- The **Logit Lens** needs no fitting. Here it mostly shows punctuation, because this layer does not yet use the output
  layer's basis.
- The **J-Lens** shows place names at layer 24. At layer 18 it does not, and with only two fitting documents that is not
  surprising. Use many more for real work.

This is one prompt. It shows how the tool works, not how good either lens is.

## Next steps

- Choose a lens in [Lens methods](lens_methods.md).
- Test whether a concept matters with [Causal interventions](causal_interventions.md).
- Read the [Scientific limitations](scientific_limitations.md) before drawing conclusions.
