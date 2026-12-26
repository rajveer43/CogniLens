"""Llama 3.2 3B. The weights are gated: accept the license on Hugging Face and log in first."""

from cognilens import CogniModel, LensSuite

model = CogniModel.from_pretrained("meta-llama/Llama-3.2-3B", device_map="auto", torch_dtype="float16")
print(model.spec)
model.verify("The capital of France is")

result = LensSuite(model, ["logit"]).analyze("The object is red and is behind the table.", positions=[-1], top_k=5)
for layer, readouts in result.layers.items():
    print(layer, readouts["logit"].labels[0][0])
