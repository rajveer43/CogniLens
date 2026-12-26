import json

import pytest

from cognilens import LensSuite, NotFittedError, WorkspaceBench
from cognilens.experiments import AnalysisSection, ComparativeExperiment, ExperimentConfig, ExperimentResults
from cognilens.experiments.runner import StageRunner, answer_token, matching_rank
from cognilens.lenses.j_lens.config import JLensConfig
from cognilens.lenses.jpp_lens import LabelledPrompt
from cognilens.lenses.jpp_lens.config import JppLensConfig
from cognilens.lenses.oracle_lens import OracleLensConfig
from cognilens.lenses.r_lens.config import RLensConfig
from cognilens.lenses.template_lens import Template, TemplateVocabulary

ALL = ["ablation", "activation_patching", "restoration"]
FAST = AnalysisSection(bootstrap_samples=200, only_correct=False)  # a random model gets nothing right


@pytest.fixture(scope="module")
def bench():
    return WorkspaceBench.create(seed=42, per_template=4)


@pytest.fixture(scope="module")
def suite(word_model, bench):
    train = [e.prompt for e in bench.filter(split="train")]
    token = word_model.tokenizer.convert_tokens_to_ids
    labelled = [LabelledPrompt(e.prompt, ((token(e.expected_answer),),), e.task) for e in bench.filter(split="train")]
    vocabulary = TemplateVocabulary([Template(w, "color", (f"the {x} is", f"color of the {x} is"))
                                     for w, x in (("red", "cup"), ("blue", "hat"), ("green", "key"))])
    base = dict(skip_first=1, rows_per_pass=16)
    configs = {"j": JLensConfig(**base), "r": RLensConfig(**base),
               "jpp": JppLensConfig(**base, num_experts=2, projection_dim=8, min_expert_positions=1, search_steps=5),
               "oracle": OracleLensConfig(layer=1, max_phrase_length=2, dictionary_lengths=(1, 2), num_phrases=3,
                                          dictionary_positions=40, teacher_phrases=3, reconstructor_steps=3,
                                          oracle_steps=2, batch_size=4)}
    out = LensSuite(word_model, ["logit", "j", "jpp", "r", "template", "oracle"], configs)
    with pytest.raises(ValueError, match="jpp needs labelled"):
        out.fit(train)
    return out.fit(train, labelled=labelled, vocabulary=vocabulary)


def test_all_six_end_to_end(word_model, suite, bench, tmp_path):
    results = ComparativeExperiment(word_model, suite, bench, ALL, analysis=FAST).run()
    stats = results.statistics
    assert {r["lens"] for r in stats["readouts"]["by_layer"]} == set(suite.lenses)
    assert stats["interventions"]["ablation"] and stats["interventions"]["patching"]
    assert all(r["damage"]["sham"]["estimate"] == 0 for r in stats["interventions"]["ablation"])
    assert all(r["p_holm"] >= r["p_value"] for r in stats["interventions"]["ablation"])
    template = [r for r in stats["readouts"]["by_layer"] if r["lens"] == "template"]
    assert all(r["not_representable"] > 0 for r in template)  # counted, not scored as misses
    results.save(tmp_path / "out")
    assert ExperimentResults.load(tmp_path / "out").statistics == stats
    identity = json.loads((tmp_path / "out/manifest.json").read_text())["identity"]
    assert identity["lenses"]["jpp"]["fit_info"]["num_experts"] == 2 and identity["dataset"]["sha256"]
    with pytest.raises(FileExistsError):
        results.save(tmp_path / "out")


def test_resume_repeats_nothing_and_matches(word_model, bench, tmp_path, monkeypatch):
    def experiment(where):
        return ComparativeExperiment(word_model, ["logit"], bench, ALL, tmp_path / where, FAST)

    whole = experiment("whole").run().statistics
    original, calls = StageRunner.readouts, []

    def crash(self, example):
        if len(calls) == 5:
            raise KeyboardInterrupt
        calls.append(example.id)
        return original(self, example)

    monkeypatch.setattr(StageRunner, "readouts", crash)
    with pytest.raises(KeyboardInterrupt):
        experiment("cut").run()
    with open(tmp_path / "cut/readouts.jsonl", "a") as f:
        f.write('{"key": "trunc')  # a write cut off by the crash
    again = []
    monkeypatch.setattr(StageRunner, "readouts", lambda s, e: again.append(e.id) or original(s, e))
    assert experiment("cut").run().statistics == whole
    assert not set(again) & set(calls) and len(again) + len(calls) == len(bench.filter(split="test"))
    with pytest.raises(ValueError, match="different experiment"):
        experiment("cut").run(seed=7)


def test_refuses_unfitted_lenses_and_bad_names(word_model, bench):
    with pytest.raises(NotFittedError):
        ComparativeExperiment(word_model, ["logit", "j"], bench).run()
    with pytest.raises(ValueError, match="Unknown interventions"):
        ComparativeExperiment(word_model, ["logit"], bench).run(interventions=["magic"])


def test_no_eligible_examples_gives_empty_results_not_zeros(word_model, bench):
    # The random model is almost never right, so there is little or nothing to intervene on.
    stats = ComparativeExperiment(word_model, ["logit"], bench, ["ablation"]).run(limit_per_task=1).statistics
    assert sum(r["n"] for r in stats["interventions"]["ablation"]) == stats["num_eligible_for_intervention"]


def test_matching_and_answer_tokens(word_model):
    assert matching_rank(["cat", " Red"], "red", False) == 2
    assert matching_rank(["bored now", "the red cup"], "red", True) == 2
    assert word_model.tokenizer.decode([answer_token(word_model, "the cup is", "red")]) == "red"


def test_config_validation(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("model: {name: x}\nlenses: [logit, telepathy]\n")
    with pytest.raises(ValueError, match="telepathy"):
        ExperimentConfig.from_yaml(path)
    config = ExperimentConfig(model={"name": "x"}, lenses=["logit", "j"])
    config.to_yaml(path)
    assert ExperimentConfig.from_yaml(path) == config
