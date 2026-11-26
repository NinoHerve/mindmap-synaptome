import numpy as np
import pytest
from scipy import stats

from synaptome.engine import (
    binomial_median_interval,
    effective_sample_size,
    independent_test,
    mann_whitney_interval,
    newcombe_interval,
    odds_ratio_interval,
    paired_test,
    signed_rank_interval,
    t_interval,
    welch_interval,
    wilson_interval,
)


def _paired_binary(a, b, c, d):
    """Matched 0/1 samples with `a` (1, 1), `b` (1, 0), `c` (0, 1) and `d` (0, 0) pairs."""
    cells = [a, b, c, d]
    return np.repeat([1, 1, 0, 0], cells).astype(float), np.repeat([1, 0, 1, 0], cells).astype(float)


# -- t and Welch ------------------------------------------------------------------------


def test_t_interval_matches_scipy():
    x = np.random.default_rng(7).normal(1, 2, 12)
    expected = stats.t.interval(0.9, df=11, loc=x.mean(), scale=stats.sem(x))
    assert t_interval(x, level=0.9) == pytest.approx(expected)


def test_t_interval_with_n_eff_inverts_ttest_ess():
    rng = np.random.default_rng(15)
    d = np.convolve(rng.normal(size=100), np.ones(8) / 8, mode="valid")[:80] + 0.5
    n_eff = effective_sample_size(d)
    low, high = t_interval(d, n_eff=n_eff)
    plain = t_interval(d)
    assert high - low > plain[1] - plain[0]
    p = paired_test(d, np.zeros_like(d), test="ttest_ess", offset=low, alternative="greater").p_value
    assert p == pytest.approx(0.025)


def test_welch_interval_inverts_welch_test():
    rng = np.random.default_rng(8)
    a, b = rng.normal(1, 1, 15), rng.normal(0, 3, 30)
    low, high = welch_interval(a, b)
    assert independent_test(a, b, "welch", offset=low, alternative="greater").p_value == pytest.approx(0.025)
    assert independent_test(a, b, "welch", offset=high, alternative="less").p_value == pytest.approx(0.025)


def test_welch_interval_without_spread_is_the_difference():
    assert welch_interval([2.0, 2.0], [1.0, 1.0, 1.0]) == (1.0, 1.0)


# -- Hodges-Lehmann ---------------------------------------------------------------------


def test_signed_rank_interval_inverts_the_exact_wilcoxon_test():
    """The lower bound is exactly where the alpha/2 one-sided Wilcoxon test flips."""
    x = np.random.default_rng(6).normal(0.4, 1, 20)
    low, high = signed_rank_interval(x)
    zeros = np.zeros_like(x)
    below = paired_test(x, zeros, offset=low - 1e-9, alternative="greater").p_value
    above = paired_test(x, zeros, offset=low + 1e-9, alternative="greater").p_value
    assert below <= 0.025 < above
    below = paired_test(x, zeros, offset=high + 1e-9, alternative="less").p_value
    above = paired_test(x, zeros, offset=high - 1e-9, alternative="less").p_value
    assert below <= 0.025 < above


def test_signed_rank_interval_large_n_uses_normal_depth():
    x = np.random.default_rng(1).normal(size=250)
    low, high = signed_rank_interval(x)
    walsh = np.sort([(x[i] + x[j]) / 2 for i in range(250) for j in range(i, 250)])
    n = 250
    k = int(np.floor(walsh.size / 2 - 1.959963984540054 * np.sqrt(n * (n + 1) * (2 * n + 1) / 24) + 0.5))
    assert (low, high) == (walsh[k - 1], walsh[walsh.size - k])


def test_mann_whitney_interval_closed_form_depth():
    rng = np.random.default_rng(8)
    a, b = rng.normal(1, 1, 12), rng.normal(0, 1, 9)
    diffs = np.sort(np.subtract.outer(a, b).ravel())
    m, n = a.size, b.size
    k = int(np.floor(m * n / 2 - stats.norm.ppf(0.975) * np.sqrt(m * n * (m + n + 1) / 12) + 0.5))
    assert mann_whitney_interval(a, b) == (diffs[k - 1], diffs[m * n - k])
    assert mann_whitney_interval(a, b)[0] < np.median(diffs) < mann_whitney_interval(a, b)[1]


def test_hodges_lehmann_intervals_too_small_are_nan():
    assert np.isnan(signed_rank_interval([1.0, 2.0, 3.0])).all()
    assert np.isnan(mann_whitney_interval([1.0], [2.0])).all()
    assert np.isnan(signed_rank_interval([])).all()


# -- Median and proportions ----------------------------------------------------------


def test_binomial_median_interval_by_hand():
    # n = 10 at 95%: P(B <= 1) = 0.0107 <= 0.025 < P(B <= 2), so k = 2
    assert binomial_median_interval(np.arange(1.0, 11.0)) == (2.0, 9.0)
    assert np.isnan(binomial_median_interval([1.0, 2.0])).all()
    assert binomial_median_interval([np.nan, *range(1, 11)]) == (2.0, 9.0)


def test_wilson_interval_matches_scipy():
    x = np.r_[np.ones(7), np.zeros(23)]
    expected = stats.binomtest(7, 30).proportion_ci(confidence_level=0.9, method="wilson")
    assert wilson_interval(x, level=0.9) == pytest.approx((expected.low, expected.high))
    assert wilson_interval(np.zeros(5))[0] == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(wilson_interval([])).all()


def test_newcombe_matches_published_example():
    """Fagerland, Lydersen & Laake (2014), airway hyper-responsiveness: -0.286 (-0.507 to -0.026)."""
    x, y = _paired_binary(1, 1, 7, 12)
    assert newcombe_interval(x, y) == pytest.approx((-0.507, -0.026), abs=5e-4)


@pytest.mark.parametrize("cells", [(0, 10, 0, 0), (10, 0, 0, 0), (0, 0, 0, 10), (5, 0, 0, 5), (3, 4, 4, 3)])
def test_newcombe_stays_in_bounds_and_contains_estimate(cells):
    x, y = _paired_binary(*cells)
    low, high = newcombe_interval(x, y)
    assert -1 <= low <= x.mean() - y.mean() <= high <= 1


def test_odds_ratio_interval_is_exact_binomial_mapped_to_odds():
    p = stats.binomtest(6, 7).proportion_ci(method="exact")
    expected = (p.low / (1 - p.low), p.high / (1 - p.high))
    assert odds_ratio_interval(*_paired_binary(14, 6, 1, 5)) == pytest.approx(expected)
    low, high = odds_ratio_interval(*_paired_binary(14, 6, 0, 5))
    assert low > 0
    assert high == np.inf
    assert np.isnan(odds_ratio_interval(*_paired_binary(5, 0, 0, 5))).all()


# -- Guard rails --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("func", "args"),
    [
        (t_interval, ([1.0, 2.0, 3.0],)),
        (welch_interval, ([1.0, 2.0], [3.0, 4.0])),
        (signed_rank_interval, ([1.0, 2.0],)),
        (mann_whitney_interval, ([1.0], [2.0])),
        (binomial_median_interval, ([1.0],)),
        (wilson_interval, ([1.0],)),
        (newcombe_interval, ([1.0], [0.0])),
        (odds_ratio_interval, ([1.0], [0.0])),
    ],
)
@pytest.mark.parametrize("level", [0.0, 1.0, 95])
def test_level_must_be_a_fraction(func, args, level):
    with pytest.raises(ValueError, match="level"):
        func(*args, level=level)


@pytest.mark.parametrize(
    ("func", "args"),
    [
        (wilson_interval, ([0.0, 0.5],)),
        (newcombe_interval, ([0.0, 2.0], [1.0, 0.0])),
        (odds_ratio_interval, ([0.0, 1.0], [3.0, 0.0])),
    ],
)
def test_binary_intervals_reject_other_values(func, args):
    with pytest.raises(ValueError, match="binary outcome coded 0/1"):
        func(*args)


def test_t_interval_edge_cases():
    assert np.isnan(t_interval([1.0])).all()
    assert t_interval([2.0, 2.0, np.nan]) == (2.0, 2.0)


# -- Coverage ------------------------------------------------------------------------------


@pytest.mark.slow
def test_intervals_cover_at_about_the_nominal_rate():
    rng = np.random.default_rng(2024)
    n_sim = 1000
    hits = dict.fromkeys(["t", "welch", "signed_rank", "mann_whitney", "median", "wilson"], 0)

    def covers(interval, truth):
        return interval[0] <= truth <= interval[1]

    for _ in range(n_sim):
        x = rng.normal(1.0, 1.0, 20)
        wide, shifted = rng.normal(0.0, 2.0, 25), rng.normal(0.0, 1.0, 25)
        hits["t"] += covers(t_interval(x), 1.0)
        hits["welch"] += covers(welch_interval(x, wide), 1.0)
        hits["signed_rank"] += covers(signed_rank_interval(x), 1.0)
        hits["mann_whitney"] += covers(mann_whitney_interval(x, shifted), 1.0)  # same shape, shift 1
        hits["median"] += covers(binomial_median_interval(x), 1.0)
        hits["wilson"] += covers(wilson_interval(rng.random(30) < 0.3), 0.3)
    for name in ("t", "welch", "signed_rank", "mann_whitney", "wilson"):
        assert hits[name] / n_sim == pytest.approx(0.95, abs=0.025), name
    assert hits["median"] / n_sim >= 0.94  # conservative by construction
