import numpy as np
import pytest
from scipy import special, stats

from synaptome.engine import (
    cles,
    cohens_d,
    cohens_dz,
    epsilon_squared,
    eta_squared,
    hedges_g,
    hedges_gz,
    hodges_lehmann,
    kendalls_w,
    mean_diff,
    odds_ratio,
    paired_test,
    partial_eta_squared_rm,
    prop_diff,
    rank_biserial,
)
from synaptome.engine import effect_sizes as es


@pytest.fixture
def two_samples():
    rng = np.random.default_rng(1)
    return rng.normal(1.0, 1.0, size=15), rng.normal(0.0, 1.5, size=20)


# -- Two independent samples --------------------------------------------------


def test_cohens_d_hand_computed():
    # means 2 and 3, both variances 1 -> pooled sd 1
    assert cohens_d([1, 2, 3], [2, 3, 4]) == pytest.approx(-1.0)


def test_hedges_g_shrinks_d_with_exact_correction(two_samples):
    a, b = two_samples
    d, g = cohens_d(a, b), hedges_g(a, b)
    df = a.size + b.size - 2
    assert abs(g) < abs(d)
    assert g / d == pytest.approx(1 - 3 / (4 * df - 1), rel=1e-3)  # classic approximation of J


@pytest.mark.parametrize("func", [cohens_d, hedges_g, lambda a, b: rank_biserial(a, b)])
def test_independent_effects_are_antisymmetric_and_positive_when_a_larger(func, two_samples):
    a, b = two_samples
    assert func(a, b) > 0
    assert func(a, b) == pytest.approx(-func(b, a))


def test_cles():
    assert cles([5, 6, 7], [1, 2, 3]) == 1.0
    assert cles([1, 2, 3], [5, 6, 7]) == 0.0
    assert cles([1, 2], [1, 2]) == 0.5
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=30), rng.normal(size=25)
    assert cles(a, b) + cles(b, a) == pytest.approx(1.0)


def test_rank_biserial_matches_mann_whitney_u(two_samples):
    a, b = two_samples
    u = stats.mannwhitneyu(a, b).statistic
    assert rank_biserial(a, b) == pytest.approx(2 * u / (a.size * b.size) - 1)


def test_nans_are_dropped(two_samples):
    a, b = two_samples
    a_nan = np.append(a, np.nan)
    assert cohens_d(a_nan, b) == pytest.approx(cohens_d(a, b))
    assert cles(a_nan, b) == pytest.approx(cles(a, b))


def test_degenerate_samples():
    assert np.isnan(cohens_d([1], [2, 3]))
    assert cohens_d([1, 1], [1, 1]) == 0.0
    assert np.isnan(cohens_d([1, 1], [2, 2]))  # zero spread, nonzero difference: undefined
    assert np.isnan(cles([], [1]))


# -- Paired -------------------------------------------------------------------


def test_cohens_dz_hand_computed():
    # differences 1, 2, 3 -> mean 2, sd 1
    assert cohens_dz([2, 4, 6], [1, 2, 3]) == pytest.approx(2.0)
    assert cohens_dz([1, 2, 3]) == pytest.approx(2.0)


def test_cohens_dz_drops_incomplete_pairs():
    assert cohens_dz([2, 4, 6, np.nan], [1, 2, 3, 10]) == pytest.approx(2.0)


def test_rank_biserial_paired_kerby_example():
    # differences 1, -2, 3, 4 (+ a zero, dropped): ranks 1..4, R+ = 8, R- = 2
    x = np.array([1, -2, 3, 4, 0])
    assert rank_biserial(x, np.zeros(5), paired=True) == pytest.approx(0.6)
    assert rank_biserial(np.zeros(5), x, paired=True) == pytest.approx(-0.6)
    assert rank_biserial([1, 2], [1, 2], paired=True) == 0.0


def test_paired_length_mismatch_raises():
    with pytest.raises(ValueError, match="same length"):
        cohens_dz([1, 2, 3], [1, 2])


# -- k groups -------------------------------------------------------------------


def test_kendalls_w_bounds():
    perfect = np.tile([1.0, 2.0, 3.0], (6, 1))
    assert kendalls_w(perfect) == pytest.approx(1.0)
    assert kendalls_w(np.ones((5, 3))) == 0.0
    rng = np.random.default_rng(3)
    assert 0 <= kendalls_w(rng.normal(size=(20, 4))) <= 1


def test_partial_eta_squared_rm_matches_paired_t_for_two_groups():
    rng = np.random.default_rng(4)
    wide = rng.normal(size=(15, 2)) + np.array([0, 0.7])
    t = paired_test(wide[:, 0], wide[:, 1], test="ttest").statistic
    df = wide.shape[0] - 1
    assert partial_eta_squared_rm(wide) == pytest.approx(t**2 / (t**2 + df))


def test_eta_squared_matches_f_oneway():
    rng = np.random.default_rng(5)
    samples = [rng.normal(m, 1, size=n) for m, n in [(0, 10), (0.5, 12), (1, 8)]]
    f = stats.f_oneway(*samples).statistic
    df1, df2 = 2, sum(s.size for s in samples) - 3
    assert eta_squared(samples) == pytest.approx(f * df1 / (f * df1 + df2))


def test_epsilon_squared_matches_kruskal():
    rng = np.random.default_rng(6)
    samples = [rng.normal(m, 1, size=10) for m in (0, 1, 2)]
    h = stats.kruskal(*samples).statistic
    assert epsilon_squared(samples) == pytest.approx(h / 29)
    assert epsilon_squared([[1, 1], [1, 1]]) == 0.0


def test_wide_must_be_2d():
    with pytest.raises(ValueError, match="2-D"):
        kendalls_w([1, 2, 3])


# -- Estimators ---------------------------------------------------------------------


def test_mean_diff_paired_drops_whole_pairs_independent_drops_values():
    a = np.array([1.0, 2.0, np.nan, 4.0])
    b = np.array([0.0, np.nan, 1.0, 1.0])
    assert mean_diff(a, b, paired=True) == pytest.approx((1 + 3) / 2)
    assert mean_diff(a, b) == pytest.approx(7 / 3 - 2 / 3)
    assert np.isnan(mean_diff([], [1.0]))


def test_hodges_lehmann_one_sample_is_median_of_walsh_averages():
    d = np.random.default_rng(5).normal(size=15)
    walsh = [(d[i] + d[j]) / 2 for i in range(15) for j in range(i, 15)]
    assert hodges_lehmann(d) == pytest.approx(np.median(walsh))
    assert hodges_lehmann(d + 1, np.ones(15), paired=True) == pytest.approx(np.median(walsh))


def test_hodges_lehmann_by_hand():
    # Walsh averages of [1, 2, 9]: 1, 1.5, 2, 5, 5.5, 9 -> median 3.5
    assert hodges_lehmann([1.0, 2.0, 9.0]) == pytest.approx(3.5)
    # pairwise differences of [3, 5] - [1, 2, 10]: 2, 1, -7, 4, 3, -5 -> median 1.5
    assert hodges_lehmann([3.0, 5.0], [1.0, 2.0, 10.0]) == pytest.approx(1.5)
    assert hodges_lehmann([np.nan, 4.0]) == 4.0
    assert np.isnan(hodges_lehmann([]))
    assert np.isnan(hodges_lehmann([1.0], []))


def test_hodges_lehmann_refuses_huge_inputs(monkeypatch):
    monkeypatch.setattr(es, "_MAX_PAIRWISE_TERMS", 10)
    with pytest.raises(ValueError, match="Walsh averages"):
        hodges_lehmann(np.arange(10.0))
    with pytest.raises(ValueError, match="pairwise differences"):
        hodges_lehmann(np.arange(4.0), np.arange(4.0))


def test_hedges_gz_is_dz_times_exact_j():
    rng = np.random.default_rng(6)
    x, y = rng.normal(1, 1, 12), rng.normal(0, 1, 12)
    df = 11
    j = special.gamma(df / 2) / (np.sqrt(df / 2) * special.gamma((df - 1) / 2))
    assert hedges_gz(x, y) == pytest.approx(cohens_dz(x, y) * j)
    assert abs(hedges_gz(x, y)) < abs(cohens_dz(x, y))
    df = 5.5
    j = special.gamma(df / 2) / (np.sqrt(df / 2) * special.gamma((df - 1) / 2))
    assert hedges_gz(x - y, n_eff=6.5) == pytest.approx(cohens_dz(x - y) * j)
    assert np.isnan(hedges_gz([1.0, 2.0]))


def test_prop_diff_and_odds_ratio_from_discordant_pairs():
    # b = 6 pairs (1, 0), c = 1 pair (0, 1), 26 pairs in all
    x = np.repeat([1, 1, 0, 0], [14, 6, 1, 5]).astype(float)
    y = np.repeat([1, 0, 1, 0], [14, 6, 1, 5]).astype(float)
    assert prop_diff(x, y) == pytest.approx(5 / 26)
    assert odds_ratio(x, y) == 6.0
    assert odds_ratio([1.0, 1.0], [0.0, 1.0]) == np.inf
    assert np.isnan(odds_ratio([1.0, 0.0], [1.0, 0.0]))
    assert np.isnan(prop_diff([np.nan], [1.0]))


@pytest.mark.parametrize("func", [prop_diff, odds_ratio])
def test_binary_estimators_reject_other_values(func):
    with pytest.raises(ValueError, match="binary outcome coded 0/1"):
        func([0.0, 2.0], [1.0, 0.0])


def test_rank_biserial_zero_methods_worked_example():
    # d = [0, 0, 0, -1, 2, 5, 7]: wilcox ranks the 4 nonzero (r = 8/10); pratt/zsplit rank all 7 (r = 14/28)
    d = np.array([0, 0, 0, -1, 2, 5, 7], dtype=float)
    zeros = np.zeros_like(d)
    assert rank_biserial(d, zeros, paired=True) == pytest.approx(0.8)
    assert rank_biserial(d, zeros, paired=True, zero_method="pratt") == pytest.approx(0.5)
    assert rank_biserial(d, zeros, paired=True, zero_method="zsplit") == pytest.approx(0.5)
    with pytest.raises(ValueError, match="Unknown zero_method"):
        rank_biserial(d, zeros, paired=True, zero_method="drop")
