import numpy as np
import pytest
from scipy import stats

from synaptome.engine import (
    StatResult,
    independent_test,
    normality,
    omnibus_independent,
    omnibus_paired,
    paired_test,
    rank_biserial,
)


@pytest.fixture
def paired_data():
    rng = np.random.default_rng(0)
    x = rng.normal(size=20)
    return x + 0.6, x + rng.normal(0, 0.8, size=20)


@pytest.fixture
def independent_data():
    rng = np.random.default_rng(1)
    return rng.normal(1.0, 1.0, size=18), rng.normal(0.0, 2.0, size=25)


# -- Paired ---------------------------------------------------------------------


def test_paired_ttest_matches_scipy(paired_data):
    x, y = paired_data
    res = paired_test(x, y, test="ttest")
    ref = stats.ttest_rel(x, y)
    assert res.statistic == pytest.approx(ref.statistic)
    assert res.p_value == pytest.approx(ref.pvalue)
    assert res.df == x.size - 1
    assert res.effect_size_type == "cohens_dz"
    assert res.effect_size > 0


def test_wilcoxon_matches_scipy(paired_data):
    x, y = paired_data
    res = paired_test(x, y)
    ref = stats.wilcoxon(x, y)
    assert res.statistic == pytest.approx(ref.statistic)
    assert res.p_value == pytest.approx(ref.pvalue)
    assert res.effect_size_type == "rank_biserial"
    assert res.n == x.size


@pytest.mark.parametrize("test", ["wilcoxon", "ttest", "ttest_ess"])
def test_paired_alternatives_are_consistent(paired_data, test):
    x, y = paired_data  # x > y on average
    greater = paired_test(x, y, test=test, alternative="greater").p_value
    less = paired_test(x, y, test=test, alternative="less").p_value
    assert greater < 0.5 < less


def test_one_sided_t_is_half_two_sided(paired_data):
    x, y = paired_data
    two = paired_test(x, y, test="ttest").p_value
    one = paired_test(x, y, test="ttest", alternative="greater").p_value
    assert one == pytest.approx(two / 2)


def test_ttest_ess_on_independent_pairs_close_to_ttest():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=300) + 0.1, rng.normal(size=300)
    ess, plain = paired_test(x, y, "ttest_ess"), paired_test(x, y, "ttest")
    assert ess.n_eff > 0.8 * 300
    assert ess.p_value == pytest.approx(plain.p_value, rel=0.5)


def test_ttest_ess_is_more_conservative_on_autocorrelated_differences():
    rng = np.random.default_rng(3)
    noise = np.convolve(rng.normal(size=320), np.ones(20) / 20, mode="valid")[:300]
    x, y = noise + 0.05, np.zeros(300)
    ess, plain = paired_test(x, y, "ttest_ess"), paired_test(x, y, "ttest")
    assert ess.n_eff < 100
    assert ess.p_value > plain.p_value
    assert ess.effect_size == plain.effect_size


def test_wilcoxon_drops_zero_differences():
    res = paired_test([1, 2, 3, 4, 5, 6], [1, 2, 2, 3, 4, 5])
    assert res.n == 4


def test_wilcoxon_all_zero_differences():
    res = paired_test([1, 2, 3], [1, 2, 3])
    assert res.n == 0
    assert np.isnan(res.p_value)
    assert res.effect_size == 0.0


def test_paired_drops_incomplete_pairs(paired_data):
    x, y = paired_data
    res = paired_test(np.append(x, np.nan), np.append(y, 1.0), test="ttest")
    assert res.n == x.size
    assert res.p_value == pytest.approx(paired_test(x, y, test="ttest").p_value)


def test_paired_ttest_constant_difference_is_nan():
    res = paired_test([2, 3, 4], [1, 2, 3], test="ttest")
    assert np.isnan(res.p_value)


# -- Independent ------------------------------------------------------------------


@pytest.mark.parametrize(("test", "equal_var"), [("ttest", True), ("welch", False)])
def test_independent_ttests_match_scipy(independent_data, test, equal_var):
    a, b = independent_data
    res = independent_test(a, b, test=test)
    ref = stats.ttest_ind(a, b, equal_var=equal_var)
    assert res.statistic == pytest.approx(ref.statistic)
    assert res.p_value == pytest.approx(ref.pvalue)
    assert res.group_sizes == (a.size, b.size)
    assert res.effect_size_type == "cohens_d"
    assert res.effect_size > 0


def test_mannwhitneyu_matches_scipy(independent_data):
    a, b = independent_data
    res = independent_test(a, b)
    ref = stats.mannwhitneyu(a, b)
    assert res.statistic == pytest.approx(ref.statistic)
    assert res.p_value == pytest.approx(ref.pvalue)
    assert res.effect_size > 0


@pytest.mark.parametrize("test", ["mannwhitneyu", "ttest", "welch"])
def test_independent_alternatives_are_consistent(independent_data, test):
    a, b = independent_data
    greater = independent_test(a, b, test=test, alternative="greater").p_value
    less = independent_test(a, b, test=test, alternative="less").p_value
    assert greater < 0.5 < less


def test_independent_degenerate_cases():
    assert np.isnan(independent_test([1, 1, 1], [1, 1]).p_value)
    assert np.isnan(independent_test([1], [2, 3], test="welch").p_value)
    with pytest.raises(ValueError, match="at least one"):
        independent_test([], [1, 2])


# -- Normality ------------------------------------------------------------------


def test_shapiro_matches_scipy():
    x = np.random.default_rng(4).normal(size=40)
    res = normality(x)
    ref = stats.shapiro(x)
    assert res.statistic == pytest.approx(ref.statistic)
    assert res.p_value == pytest.approx(ref.pvalue)
    assert res.effect_size_type is None


def test_normality_detects_skew():
    x = np.random.default_rng(5).exponential(size=200)
    assert normality(x).p_value < 0.001
    assert normality(x, test="normaltest").p_value < 0.001


@pytest.mark.parametrize(
    ("x", "test"), [([1.0, 2.0], "shapiro"), (list(range(5)), "normaltest"), ([3.0] * 10, "shapiro")]
)
def test_normality_too_small_or_constant(x, test):
    res = normality(x, test=test)
    assert np.isnan(res.p_value)
    assert res.n == len(x)


# -- Omnibus ----------------------------------------------------------------------


@pytest.fixture
def wide():
    rng = np.random.default_rng(6)
    return rng.normal(size=(12, 4)) + rng.normal(size=(12, 1)) + [0, 0.6, 1.2, 1.8]


def test_friedman_matches_scipy(wide):
    res = omnibus_paired(wide)
    ref = stats.friedmanchisquare(*wide.T)
    assert res.statistic == pytest.approx(ref.statistic)
    assert res.p_value == pytest.approx(ref.pvalue)
    assert res.effect_size == pytest.approx(ref.statistic / (12 * 3))


def test_rm_anova_with_two_groups_equals_paired_t_squared(wide):
    res = omnibus_paired(wide[:, :2], test="rm_anova")
    t = paired_test(wide[:, 0], wide[:, 1], test="ttest")
    assert res.statistic == pytest.approx(t.statistic**2)
    assert res.p_value == pytest.approx(t.p_value)


def test_rm_anova_effect_size_consistent_with_f(wide):
    res = omnibus_paired(wide, test="rm_anova")
    df1, df2 = res.df
    assert res.effect_size == pytest.approx(res.statistic * df1 / (res.statistic * df1 + df2))
    assert res.p_value < 0.05


def test_rm_anova_ignores_constant_subject_offsets(wide):
    shifted = wide + np.arange(12)[:, None] * 100
    assert omnibus_paired(shifted, "rm_anova").statistic == pytest.approx(
        omnibus_paired(wide, "rm_anova").statistic
    )


def test_omnibus_paired_drops_incomplete_rows(wide):
    with_nan = np.vstack([wide, [np.nan, 1, 2, 3]])
    assert omnibus_paired(with_nan).n == 12


def test_omnibus_paired_needs_enough_groups(wide):
    with pytest.raises(ValueError, match="at least 3"):
        omnibus_paired(wide[:, :2], test="friedman")
    with pytest.raises(ValueError, match="No subject"):
        omnibus_paired(np.full((3, 3), np.nan))


@pytest.mark.parametrize(("test", "scipy_func"), [("kruskal", stats.kruskal), ("anova", stats.f_oneway)])
def test_omnibus_independent_matches_scipy(test, scipy_func):
    rng = np.random.default_rng(7)
    samples = [rng.normal(m, 1, size=n) for m, n in [(0, 10), (0.8, 14), (1.5, 9)]]
    res = omnibus_independent(samples, test=test)
    ref = scipy_func(*samples)
    assert res.statistic == pytest.approx(ref.statistic)
    assert res.p_value == pytest.approx(ref.pvalue)
    assert res.group_sizes == (10, 14, 9)


def test_one_way_anova_with_two_groups_equals_student_t_squared(independent_data):
    a, b = independent_data
    res = omnibus_independent([a, b], test="anova")
    assert res.statistic == pytest.approx(independent_test(a, b, test="ttest").statistic ** 2)


def test_omnibus_independent_invalid():
    with pytest.raises(ValueError, match="at least 2 groups"):
        omnibus_independent([[1, 2, 3]])
    with pytest.raises(ValueError, match="non-NaN"):
        omnibus_independent([[1, 2], [np.nan]])
    assert np.isnan(omnibus_independent([[1, 1], [1, 1]]).p_value)


# -- Behaviour across tests --------------------------------------------------------


@pytest.mark.parametrize(
    ("func", "args", "match"),
    [
        (paired_test, ([1, 2], [1, 2]), "Unknown paired test"),
        (independent_test, ([1, 2], [1, 2]), "Unknown independent test"),
        (normality, ([1, 2, 3],), "Unknown normality test"),
        (omnibus_paired, (np.ones((3, 3)),), "Unknown paired omnibus test"),
        (omnibus_independent, ([[1], [2]],), "Unknown independent omnibus test"),
    ],
)
def test_unknown_test_name(func, args, match):
    with pytest.raises(ValueError, match=match):
        func(*args, test="magic")


def test_unknown_alternative():
    with pytest.raises(ValueError, match="alternative"):
        paired_test([1, 2], [2, 1], alternative="sideways")


def test_planted_effect_is_detected_by_every_two_sample_test():
    rng = np.random.default_rng(8)
    x = rng.normal(size=40)
    y = x - 1.5 + rng.normal(0, 0.5, size=40)
    for test in ("wilcoxon", "ttest", "ttest_ess"):
        assert paired_test(x, y, test=test).p_value < 0.001
    for test in ("mannwhitneyu", "ttest", "welch"):
        assert independent_test(x, y, test=test).p_value < 0.001


@pytest.mark.parametrize(("func", "test"), [(paired_test, "ttest"), (independent_test, "mannwhitneyu")])
def test_false_positive_rate_close_to_alpha_under_the_null(func, test):
    rng = np.random.default_rng(9)
    p = np.array([func(rng.normal(size=20), rng.normal(size=20), test=test).p_value for _ in range(600)])
    assert 0.02 < np.mean(p < 0.05) < 0.09


def test_stat_result_to_dict():
    res = paired_test([1, 2, 3, 4], [0, 2, 1, 2], test="ttest")
    d = res.to_dict()
    assert d["test"] == "ttest"
    assert set(d) == set(StatResult.__dataclass_fields__)


# -- Offset, zero_method, McNemar ---------------------------------------------------


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_paired_offset_matches_scipy_on_shifted_data(paired_data, alternative):
    x, y = paired_data
    t = paired_test(x, y, test="ttest", offset=0.3, alternative=alternative)
    ref = stats.ttest_rel(x - 0.3, y, alternative=alternative)
    assert (t.statistic, t.p_value) == pytest.approx((ref.statistic, ref.pvalue))
    w = paired_test(x, y, offset=0.3, alternative=alternative)
    ref = stats.wilcoxon(x - y - 0.3, alternative=alternative)
    assert (w.statistic, w.p_value) == pytest.approx((ref.statistic, ref.pvalue))
    assert t.offset == w.offset == 0.3


def test_offset_leaves_the_effect_size_on_the_raw_difference(paired_data, independent_data):
    x, y = paired_data
    for test in ("wilcoxon", "ttest", "ttest_ess"):
        assert paired_test(x, y, test, offset=0.5).effect_size == paired_test(x, y, test).effect_size
    a, b = independent_data
    for test in ("mannwhitneyu", "ttest", "welch"):
        assert (
            independent_test(a, b, test, offset=0.5).effect_size == independent_test(a, b, test).effect_size
        )


@pytest.mark.parametrize(
    ("test", "ref"),
    [
        ("mannwhitneyu", stats.mannwhitneyu),
        ("ttest", lambda a, b, **kw: stats.ttest_ind(a, b, equal_var=True, **kw)),
        ("welch", lambda a, b, **kw: stats.ttest_ind(a, b, equal_var=False, **kw)),
    ],
)
@pytest.mark.parametrize("alternative", ["two-sided", "greater"])
def test_independent_offset_matches_scipy_on_shifted_data(independent_data, test, ref, alternative):
    a, b = independent_data
    res = independent_test(a, b, test=test, offset=0.4, alternative=alternative)
    expected = ref(a - 0.4, b, alternative=alternative)
    assert (res.statistic, res.p_value) == pytest.approx((expected.statistic, expected.pvalue))


def test_offset_makes_a_margin_question():
    # x beats y by about 1: significantly more than 0.5, not more than 1.5
    rng = np.random.default_rng(9)
    y = rng.normal(size=40)
    x = y + 1 + rng.normal(0, 0.3, size=40)
    assert paired_test(x, y, "ttest", offset=0.5, alternative="greater").p_value < 0.001
    assert paired_test(x, y, "ttest", offset=1.5, alternative="greater").p_value > 0.5


@pytest.mark.parametrize("zero_method", ["pratt", "zsplit"])
def test_wilcoxon_zero_method_matches_scipy(zero_method):
    d = np.array([0, 0, 0, -1, 2, 5, 7, 3, -0.5, 4, 1.5, 6], dtype=float)
    res = paired_test(d, np.zeros_like(d), zero_method=zero_method)
    ref = stats.wilcoxon(d, zero_method=zero_method)
    assert (res.statistic, res.p_value) == pytest.approx((ref.statistic, ref.pvalue))
    assert res.n == d.size
    assert res.zero_method == zero_method
    assert res.effect_size == pytest.approx(rank_biserial(d, np.zeros_like(d), True, zero_method))


def test_wilcoxon_zero_method_wilcox_drops_zeros():
    d = np.array([0, 0, 0, -1, 2, 5, 7, 3, -0.5, 4, 1.5, 6], dtype=float)
    res = paired_test(d, np.zeros_like(d))
    ref = stats.wilcoxon(d[d != 0])
    assert (res.statistic, res.p_value) == pytest.approx((ref.statistic, ref.pvalue))
    assert (res.n, res.zero_method) == (9, "wilcox")


def test_wilcoxon_zeros_are_counted_after_the_offset():
    res = paired_test([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], np.zeros(6), offset=2.0)
    assert res.n == 5


def _paired_binary(a, b, c, d):
    """Matched 0/1 samples with `a` (1, 1), `b` (1, 0), `c` (0, 1) and `d` (0, 0) pairs."""
    cells = [a, b, c, d]
    return np.repeat([1, 1, 0, 0], cells).astype(float), np.repeat([1, 0, 1, 0], cells).astype(float)


def test_mcnemar_is_the_exact_binomial_test_on_discordant_pairs():
    x, y = _paired_binary(14, 6, 1, 5)
    res = paired_test(x, y, test="mcnemar")
    assert res.p_value == pytest.approx(stats.binomtest(6, 7, 0.5).pvalue) == pytest.approx(0.125)
    assert (res.statistic, res.n) == (6.0, 26)
    assert (res.effect_size, res.effect_size_type) == (pytest.approx(5 / 26), "prop_diff")
    greater = paired_test(x, y, test="mcnemar", alternative="greater").p_value
    assert greater == pytest.approx(stats.binomtest(6, 7, 0.5, alternative="greater").pvalue)


def test_mcnemar_without_discordant_pairs():
    res = paired_test(*_paired_binary(5, 0, 0, 5), test="mcnemar")
    assert res.p_value == 1.0
    assert res.effect_size == 0.0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"test": "mcnemar", "offset": 0.1}, "offset"),
        ({"test": "ttest", "zero_method": "pratt"}, "zero_method"),
        ({"zero_method": "magic"}, "Unknown zero_method"),
    ],
)
def test_paired_guard_rails(kwargs, match):
    x, y = _paired_binary(3, 2, 1, 2)
    with pytest.raises(ValueError, match=match):
        paired_test(x, y, **kwargs)


def test_mcnemar_needs_binary_values():
    with pytest.raises(ValueError, match="binary outcome coded 0/1"):
        paired_test([0, 1, 0.5], [1, 0, 0], test="mcnemar")
