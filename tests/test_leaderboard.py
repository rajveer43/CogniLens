import json
import shutil

import pytest

from cognilens import LensSuite
from cognilens.cli import main as cli
from cognilens.experiments.runner import StageRunner
from cognilens.leaderboard import SubmissionError, build, load_submission, protocol, protocol_layers
from cognilens.leaderboard.scoring import score_lens, score_model


@pytest.fixture(scope="module")
def board(word_model, tmp_path_factory):
    """Two real submissions from a tiny random model."""
    root = tmp_path_factory.mktemp("board")
    patch = pytest.MonkeyPatch()
    patch.setattr(word_model, "name", "test/tiny-words")
    patch.setattr(protocol, "_revision", lambda model: "a" * 40)
    protocol.run_models(word_model, root / "submissions" / "tiny", "someone")
    protocol.run_lenses(word_model, "logit", root / "submissions" / "tiny-logit", "someone")
    (root / "reproduced.json").write_text('["tiny"]')
    yield root
    patch.undo()


@pytest.fixture
def copy(board, tmp_path):
    shutil.copytree(board, tmp_path / "b")
    return tmp_path / "b"


def lines(folder):
    return (folder / "predictions.jsonl").read_text().splitlines()


def edit(folder, **changes):
    entry = json.loads((folder / "entry.json").read_text())
    for key, value in changes.items():
        part, _, field = key.partition("__")
        if field:
            entry[part][field] = value
        else:
            entry[part] = value
    (folder / "entry.json").write_text(json.dumps(entry))


def test_the_official_dataset_has_not_changed():
    assert len(protocol.protocol_dataset().filter(split="test")) == 125
    assert protocol_layers(30) == [6, 12, 18, 24]


def test_scores_match_the_experiment_runner(board, word_model):
    submission = load_submission(board / "submissions" / "tiny")
    scores = score_model(submission)
    stage = StageRunner(word_model, LensSuite(word_model, ["logit"]), [], None, "all", 10, 42)
    rows = []
    for e in protocol.protocol_dataset().filter(split="test"):
        row = stage.baseline(e)[0]
        assert row["answer_id"] in protocol.accepted_answers(word_model, e)
        rows.append(row | {"correct": row["top_token"] in protocol.accepted_answers(word_model, e)})
    for family, interval in scores["families"].items():
        correct = [r["correct"] for r in rows if r["task"] == family and r["scorable"]]
        assert interval["n"] == len(correct) and interval["estimate"] == round(sum(correct) / len(correct), 4)
    assert "automatic_control" not in scores["families"] and scores["automatic_control"]["n"] <= 5

    lens = load_submission(board / "submissions" / "tiny-logit")
    layer, scores = lens.entry.lens.layer, score_lens(lens)
    stage = StageRunner(word_model, LensSuite(word_model, ["logit"]), [layer], [layer], "all", 10, 42)
    rows = [stage.readouts(e)[0] for e in protocol.protocol_dataset().filter(split="test")]
    hits = [r["rank"] is not None for r in rows if r["representable"]]
    assert scores["recall"]["estimate"] == round(sum(hits) / len(hits), 4)


def test_capital_letters_do_not_decide_the_score(word_model, monkeypatch):
    ids = {"no": 1, "No": 2, "yes": 3, "Yes": 4, "blue": 5, "Blue": 7, "black": 6, "Black": 7}
    monkeypatch.setattr(protocol, "answer_token", lambda model, prompt, answer: ids[answer])
    example = next(e for e in protocol.protocol_dataset() if e.expected_answer == "no")
    assert protocol.accepted_answers(word_model, example) == [1, 2]
    color = example.model_copy(update={"expected_answer": "blue", "counterpart_answer": "black"})
    assert protocol.accepted_answers(word_model, color) == [5]  # both capitalised words start with token 7


def test_build_is_deterministic_and_marks_reproduced(copy, tmp_path):
    first = build(copy, tmp_path / "1.json")
    build(copy, tmp_path / "2.json")
    assert (tmp_path / "1.json").read_text() == (tmp_path / "2.json").read_text()
    assert first["models"][0]["status"] == "Reproduced"
    assert first["lenses"][0]["rows"][0]["status"] == "Self-reported"


@pytest.mark.parametrize("change, message", [
    ({"dataset__fingerprint": "0" * 64}, "fingerprint"), ({"protocol_version": "2"}, "protocol_version"),
    ({"score": 0.99}, "score"), ({"model__accuracy": 1.0}, "accuracy"), ({"submission_id": "other"}, "folder name"),
    ({"notes": "ask me@example.com"}, "private"), ({"code_url": "javascript:alert(1)"}, "code_url"),
    ({"model__revision": "main"}, "revision"), ({"date": "2026-13-40"}, "date")])
def test_bad_entries_are_refused(copy, change, message):
    folder = copy / "submissions" / "tiny"
    edit(folder, **change)
    with pytest.raises(SubmissionError, match=message):
        load_submission(folder)


def test_every_example_must_appear_once(copy):
    folder = copy / "submissions" / "tiny"
    rows = lines(folder)
    unknown = json.dumps(json.loads(rows[0]) | {"example": "cognibench_9999"})
    for changed, message in ((rows[1:], "missing"), ([*rows, rows[0]], "more than once"),
                             ([*rows, unknown], "unknown")):
        (folder / "predictions.jsonl").write_text("\n".join(changed))
        with pytest.raises(SubmissionError, match=message):
            load_submission(folder)


def test_layer_must_be_the_validation_choice(copy):
    folder = copy / "submissions" / "tiny-logit"
    edit(folder, lens__layer=0)
    with pytest.raises(SubmissionError, match="validation"):
        load_submission(folder)


def test_one_invalid_submission_stops_the_build(copy, tmp_path):
    (copy / "submissions" / "tiny" / "extra.py").write_text("")
    with pytest.raises(SubmissionError, match=r"extra\.py"):
        build(copy, tmp_path / "out.json")
    assert not (tmp_path / "out.json").exists()


def test_null_is_not_zero(copy):
    folder = copy / "submissions" / "tiny"
    rows = [json.loads(x) for x in lines(folder)]
    first = next(r for r in rows if r["scorable"])
    before = score_model(load_submission(folder))
    first |= {"scorable": False, "top_token": None, "answer_logprob": None, "confidence": None}
    (folder / "predictions.jsonl").write_text("\n".join(map(json.dumps, rows)))
    after = score_model(load_submission(folder))
    assert after["unscorable"] == before["unscorable"] + 1
    assert sum(f["n"] for f in after["families"].values()) == sum(f["n"] for f in before["families"].values()) - 1
    first["answer_logprob"] = -1.0
    (folder / "predictions.jsonl").write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(SubmissionError, match="scorable"):
        load_submission(folder)


def test_cli(copy, tmp_path, capsys):
    good = copy / "submissions" / "tiny"
    assert cli.main(["leaderboard", "validate", str(good)]) == 0
    assert cli.main(["leaderboard", "build", "--root", str(copy), "--output", str(tmp_path / "o.json")]) == 0
    (good / "entry.json").write_text("{}")
    assert cli.main(["leaderboard", "validate", str(good)]) == 1
    assert "entry.json" in capsys.readouterr().err
