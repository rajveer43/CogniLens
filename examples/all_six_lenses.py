"""Fit all six lenses and compare them. Sizes are tiny so it finishes quickly; readouts will be poor."""

import json
import sys
from pathlib import Path

from cognilens import CogniModel, LensSuite
from cognilens.lenses.j_lens.config import JLensConfig
from cognilens.lenses.jpp_lens import LabelledPrompt
from cognilens.lenses.jpp_lens.config import JppLensConfig
from cognilens.lenses.oracle_lens import OracleLensConfig
from cognilens.lenses.r_lens.config import RLensConfig
from cognilens.lenses.template_lens import TemplateVocabulary

HERE = Path(__file__).parent
LAYER = 18


def fit_suite(model: CogniModel) -> LensSuite:
    base = {"max_length": 40, "rows_per_pass": 48}
    suite = LensSuite(model, ["logit", "j", "jpp", "r", "template", "oracle"], configs={
        "j": JLensConfig(**base),
        "r": RLensConfig(**base),
        "jpp": JppLensConfig(**base, num_experts=2, projection_dim=16, min_expert_positions=10, search_steps=20),
        "oracle": OracleLensConfig(layer=LAYER, max_phrase_length=4, dictionary_lengths=(2, 4), num_phrases=3,
                                   dictionary_positions=100, teacher_phrases=3, reconstructor_steps=10,
                                   oracle_steps=5, batch_size=4)})
    rows = [json.loads(line) for line in (HERE / "labelled.jsonl").read_text().splitlines()]
    labelled = [LabelledPrompt.from_concepts(model.tokenizer, r["prompt"], r["concepts"], r["group"]) for r in rows]
    corpus = (HERE / "corpus.txt").read_text().splitlines()[:4]
    return suite.fit(corpus, labelled=labelled, vocabulary=TemplateVocabulary.starter(), layers=[LAYER])


if __name__ == "__main__":
    model = CogniModel.from_pretrained(sys.argv[1] if len(sys.argv) > 1 else "HuggingFaceTB/SmolLM2-135M",
                                       torch_dtype="float32")
    result = fit_suite(model).analyze("The object is red and is behind the table.", layers=[LAYER], positions=[-1],
                                      top_k=5)
    for name, readout in result.layers[LAYER].items():
        print(f"{name:9}", readout.labels[0][0])
