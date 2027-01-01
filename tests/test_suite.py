import json

import pytest

from cognilens import LensSuite, NotFittedError
from cognilens.lenses import LENSES
from cognilens.lenses.j_lens.config import JLensConfig
from cognilens.lenses.registry import DECODER_LENSES


def test_all_lenses_registered_and_unfitted_lenses_refuse(qwen, ids):
    assert set(LENSES) == {"logit", "j", "jpp", "r", "template", "oracle", "v"}
    assert set(DECODER_LENSES) == set(LENSES) - {"v"}
    suite = LensSuite(qwen, DECODER_LENSES)
    assert [n for n, s in suite.status().items() if s["fitted"]] == ["logit"]
    with pytest.raises(NotFittedError, match="jpp"):
        suite.analyze(ids)
    assert suite.analyze(ids, lenses=["logit"]).skipped == {}


def test_selection_coverage_and_serialization(qwen, ids, tmp_path):
    suite = LensSuite(qwen, ["logit", "j"], configs={"j": JLensConfig(skip_first=2)})
    suite["j"].fit([ids[:1]])
    result = suite.analyze(ids, layers=[0, 2], positions=[-1, 3], top_k=4)
    assert result.layers[0]["j"].scores.shape == (2, 2, 4)
    assert result.metadata["positions"] == [11, 3] and result.metadata["evidence"] == "correlational"
    assert "j" not in result.layers[2] and result.skipped == {"j": [2]}  # reported, not invented
    result.save(tmp_path / "r.json")
    assert json.loads((tmp_path / "r.json").read_text())["layers"]["0"]["logit"]["score_kind"] == "probability"
    with pytest.raises(ValueError, match="not in this suite"):
        suite.analyze(ids, lenses=["r"])
    with pytest.raises(ValueError, match="invalid for 12 tokens"):
        suite.analyze(ids, positions=[12])
