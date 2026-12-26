"""Qwen3-4B in half precision (about 8 GB of weights)."""

from cognilens import CogniModel, LensSuite

model = CogniModel.from_pretrained("Qwen/Qwen3-4B", device_map="auto", torch_dtype="float16")
print(model.spec)
model.verify("The capital of France is")

result = LensSuite(model, ["logit"]).analyze("The object is red and is behind the table.", positions=[-1], top_k=5)
for layer, readouts in result.layers.items():
    print(layer, readouts["logit"].labels[0][0])
