"""Read a prompt with the Logit Lens and a quickly fitted J-Lens on a small model."""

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
