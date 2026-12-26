import pandas as pd
import pytest

from cognilens import CogniBench
from cognilens.benchmarks import task_names
from cognilens.benchmarks.metrics import calibration_error, classification, first_rank, ndcg_at_k, recall_at_k


@pytest.fixture(scope="module")
def bench():
    return CogniBench.create(seed=42)


def test_every_category_and_split_with_unique_prompts(bench):
    assert {e.task for e in bench} == set(task_names()) and len(task_names()) == 7
    assert all({e.split for e in bench if e.task == t} == {"train", "validation", "test"} for t in task_names())
    assert len({e.prompt for e in bench}) == len(bench)


def test_templates_do_not_leak_across_splits(bench):
    groups = [{e.template_id for e in bench.filter(split=s)} for s in ("train", "validation", "test")]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])


def test_counterparts_change_the_answer(bench):
    for e in bench:
        assert e.counterpart_answer != e.expected_answer and e.counterpart_prompt != e.prompt
        if e.intermediate:
            assert e.intermediate in e.prompt


def test_yes_no_items_are_not_one_sided(bench):
    answers = [e.expected_answer for e in bench.filter(task="metacognition")]
    assert answers.count("yes") * 2 == len(answers)
    for split in ("train", "validation", "test"):
        kept = [e.expected_answer for e in bench.filter(split=split, task="metacognition")]
        assert kept.count("yes") == kept.count("no") == 10


def test_seeded_and_exported(bench, tmp_path):
    assert CogniBench.create(seed=42).fingerprint == bench.fingerprint != CogniBench.create(seed=1).fingerprint
    bench.to_jsonl(tmp_path / "b.jsonl")
    bench.to_csv(tmp_path / "b.csv")
    assert CogniBench.from_jsonl(tmp_path / "b.jsonl").fingerprint == bench.fingerprint
    assert len(pd.read_csv(tmp_path / "b.csv")) == len(bench)
    with pytest.raises(ValueError, match="Unknown categories"):
        CogniBench.create(categories=["qualia"])


def test_metrics():
    assert first_rank(["a", " Spider "], ["spider"]) == 2 and first_rank(["a"], ["b"]) is None
    assert recall_at_k([1, 5, None], 3) == pytest.approx(1 / 3)
    assert ndcg_at_k([1, 3, None], 3) == pytest.approx((1 + 0.5) / 3)
    assert classification([False, False], [True, False])["precision"] is None
    assert classification([True, True], [True, False])["f1"] == pytest.approx(2 / 3)
    assert calibration_error([0.8] * 10, [True] * 8 + [False] * 2) == pytest.approx(0)
