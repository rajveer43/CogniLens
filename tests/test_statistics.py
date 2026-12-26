import numpy as np
import pytest
from scipy import stats

from cognilens.analysis.similarity import persistence, topk_overlap
from cognilens.analysis.statistics import cohens_dz, holm, mcnemar, paired_bootstrap, paired_permutation


def test_against_scipy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0.4, 1, 10), rng.normal(0, 1, 10)
    exact = stats.permutation_test((a, b), lambda x, y: np.mean(x - y), permutation_type="samples").pvalue
    assert paired_permutation(a, b) == pytest.approx(exact)
    a, b = rng.normal(0.4, 1, 40), rng.normal(0, 1, 40)
    assert paired_permutation(a, b) == pytest.approx(stats.ttest_rel(a, b).pvalue, abs=0.02)
    interval = paired_bootstrap(a, b)
    t = stats.ttest_rel(a, b).confidence_interval()
    assert (interval.low, interval.high) == pytest.approx((t.low, t.high), abs=0.08)


def test_known_values():
    assert mcnemar([1] * 8 + [0] * 2, [0] * 8 + [1] * 2) == pytest.approx(stats.binomtest(8, 10).pvalue)
    assert mcnemar([1, 0], [1, 0]) == 1.0
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert cohens_dz([1, 1], [0, 0]) is None
    assert persistence({0: True, 4: False, 8: True, 12: True}) == 2
    assert topk_overlap([" Red", "blue"], ["red", ""]) == 0.5


def test_layers_sort_as_numbers():
    from cognilens.analysis.causal import _group
    assert [k for _, k in _group([{"a": "j", "b": x} for x in (12, 6, 24)], "a", "b")] == [6, 12, 24]


def test_missing_values_are_an_error():
    with pytest.raises(ValueError, match="missing"):
        paired_bootstrap([1, float("nan")], [0, 0])
    with pytest.raises(ValueError, match="equal"):
        paired_permutation([1], [1, 2])


def test_stratified_mean_weights_groups_equally():
    from cognilens.analysis.statistics import stratified_bootstrap_mean
    out = stratified_bootstrap_mean([[1.0] * 30, [0.0] * 2])
    assert (out.estimate, out.low, out.high, out.n) == (0.5, 0.5, 0.5, 32)
