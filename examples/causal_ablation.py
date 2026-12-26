"""Ablate a Logit Lens direction and compare with a random change of the same size."""

from cognilens import CausalIntervention, CogniModel, LensSuite
from cognilens.experiments.runner import answer_token
from cognilens.interventions import ablate, norm_matched, sham

model = CogniModel.from_pretrained("HuggingFaceTB/SmolLM2-135M", torch_dtype="float32")
prompt, layer = "The opposites are hot and", 24
answer = answer_token(model, prompt, "cold")
direction = LensSuite(model, ["logit"])["logit"].concept_direction("cold", layer)

engine = CausalIntervention(model)
baseline, logits = engine.run(prompt, answer)
print(f"{'baseline':13} log p = {baseline.answer_logprob:.3f}")
for name, edit in {"ablated": ablate(direction), "norm-matched": norm_matched(direction, seed=0),
                   "sham": sham()}.items():
    out, _ = engine.run(prompt, answer, {layer: edit}, condition=name, baseline_logits=logits)
    print(f"{name:13} log p = {out.answer_logprob:.3f}  KL = {out.kl_from_baseline:.4f}")
