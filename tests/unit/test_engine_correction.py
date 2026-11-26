import numpy as np
import pytest

from synaptome.engine import correct_pvalues

P = [0.01, 0.04, 0.03, 0.005]


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("none", [0.01, 0.04, 0.03, 0.005]),
        ("bonferroni", [0.04, 0.16, 0.12, 0.02]),
        # sorted: .005*4=.02, .01*3=.03, .03*2=.06, .04*1=.04 -> running max
        ("holm", [0.03, 0.06, 0.06, 0.02]),
        # sorted p*m/rank: .02, .02, .04, .04 -> running min from the top
        ("fdr_bh", [0.02, 0.04, 0.04, 0.02]),
    ],
)
def test_known_values(method, expected):
    p_corrected, significant = correct_pvalues(P, method=method, alpha=0.05)
    np.testing.assert_allclose(p_corrected, expected)
    np.testing.assert_array_equal(significant, np.array(expected) <= 0.05)


def test_fdr_by_is_bh_times_harmonic_number():
    bh, _ = correct_pvalues(P, method="fdr_bh")
    by, _ = correct_pvalues(P, method="fdr_by")
    harmonic = sum(1 / i for i in range(1, len(P) + 1))
    np.testing.assert_allclose(by, np.minimum(bh * harmonic, 1))


def test_method_ordering():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.2, size=20)
    bh, _ = correct_pvalues(p, "fdr_bh")
    holm, _ = correct_pvalues(p, "holm")
    bonf, _ = correct_pvalues(p, "bonferroni")
    assert np.all(p <= bh + 1e-15)
    assert np.all(bh <= holm + 1e-15)
    assert np.all(holm <= bonf + 1e-15)
    assert np.all(bonf <= 1)


def test_nan_excluded_from_family():
    p_corrected, significant = correct_pvalues([0.01, np.nan, 0.02], method="bonferroni")
    np.testing.assert_allclose(p_corrected, [0.02, np.nan, 0.04])
    np.testing.assert_array_equal(significant, [True, False, True])


def test_all_nan_and_empty():
    p_corrected, significant = correct_pvalues([np.nan, np.nan], method="fdr_bh")
    assert np.all(np.isnan(p_corrected))
    assert not significant.any()
    p_corrected, significant = correct_pvalues([], method="holm")
    assert p_corrected.size == 0
    assert significant.size == 0


def test_does_not_mutate_input():
    p = np.array(P)
    correct_pvalues(p, "bonferroni")
    np.testing.assert_array_equal(p, P)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"method": "magic"}, "Unknown correction"),
        ({"alpha": 0}, "alpha"),
        ({"alpha": 1.5}, "alpha"),
    ],
)
def test_invalid_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        correct_pvalues(P, **kwargs)


def test_out_of_range_p_values():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        correct_pvalues([0.5, 1.2])
