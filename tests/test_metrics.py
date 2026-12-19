import math

import pytest

from llm_eval import metrics


def test_kappa_perfect_and_chance():
    assert metrics.cohens_kappa("aabb", "aabb") == pytest.approx(1.0)
    # Raters agree exactly as often as chance predicts -> 0
    assert metrics.cohens_kappa("abab", "aabb") == pytest.approx(0.0)


def test_kappa_known_value():
    # Classic 2x2 example: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no -> kappa 0.4
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert metrics.cohens_kappa(a, b) == pytest.approx(0.4)


def test_kappa_single_label():
    assert metrics.cohens_kappa("aaaa", "aaaa") == 1.0


def test_weighted_kappa_penalises_far_misses_more():
    human = [1, 2, 3, 4, 5] * 4
    near = [min(5, h + 1) for h in human]
    far = [6 - h for h in human]
    assert metrics.quadratic_weighted_kappa(near, human, 1, 5) > metrics.quadratic_weighted_kappa(far, human, 1, 5)
    assert metrics.quadratic_weighted_kappa(far, human, 1, 5) < 0


def test_spearman_is_rank_based():
    a = [1, 2, 3, 4, 5]
    assert metrics.spearman(a, [10, 20, 30, 40, 500]) == pytest.approx(1.0)
    assert metrics.spearman(a, [5, 4, 3, 2, 1]) == pytest.approx(-1.0)


def test_spearman_ties_and_constant():
    assert metrics.spearman([1, 1, 2, 2], [1, 1, 2, 2]) == pytest.approx(1.0)
    assert math.isnan(metrics.spearman([1, 1, 1], [1, 2, 3]))


def test_bootstrap_ci_contains_mean_and_is_deterministic():
    vals = [0.0, 1.0] * 50
    mean, lo, hi = metrics.bootstrap_ci(vals)
    assert mean == pytest.approx(0.5)
    assert lo < 0.5 < hi
    assert metrics.bootstrap_ci(vals) == (mean, lo, hi)


def test_paired_bootstrap_detects_clear_winner():
    diff, p = metrics.paired_bootstrap_diff([0.9] * 20, [0.2] * 20)
    assert diff == pytest.approx(0.7)
    assert p == 0.0


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        metrics.cohens_kappa([1, 2], [1])


@pytest.mark.parametrize("k,label", [(-0.1, "poor"), (0.1, "slight"), (0.5, "moderate"), (0.9, "almost perfect")])
def test_interpret_kappa(k, label):
    assert metrics.interpret_kappa(k) == label
