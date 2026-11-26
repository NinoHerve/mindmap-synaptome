import numpy as np
import pytest
from scipy import stats

from synaptome.engine import (
    bootstrap_bias,
    bootstrap_ci,
    bootstrap_draws,
    bootstrap_interval,
    bootstrap_pvalue,
    cohens_dz,
    hedges_g,
    jackknife_acceleration,
    jackknife_values,
    mean_diff,
)


@pytest.fixture
def normal_sample():
    return np.random.default_rng(0).normal(10.0, 2.0, size=60)


def _t_interval(x, confidence=0.95):
    half = stats.t.ppf(0.5 + confidence / 2, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
    return x.mean() - half, x.mean() + half


@pytest.mark.parametrize("method", ["percentile", "bca"])
def test_mean_ci_close_to_t_interval(normal_sample, method):
    low, high = bootstrap_ci(np.mean, normal_sample, interval=method, n_boot=4000, seed=1)
    t_low, t_high = _t_interval(normal_sample)
    width = t_high - t_low
    assert low == pytest.approx(t_low, abs=0.15 * width)
    assert high == pytest.approx(t_high, abs=0.15 * width)
    assert low < normal_sample.mean() < high


def test_seed_makes_it_reproducible(normal_sample):
    assert bootstrap_ci(np.mean, normal_sample, seed=3) == bootstrap_ci(np.mean, normal_sample, seed=3)


def test_wider_with_higher_confidence(normal_sample):
    low90, high90 = bootstrap_ci(np.mean, normal_sample, level=0.90, seed=0)
    low99, high99 = bootstrap_ci(np.mean, normal_sample, level=0.99, seed=0)
    assert low99 < low90 < high90 < high99


def test_paired_keeps_pairs_together():
    x = np.random.default_rng(2).normal(size=30)

    def max_gap(a, b):
        return float(np.max(np.abs(a - b)))

    assert bootstrap_ci(max_gap, x, x, paired=True, seed=0) == (0.0, 0.0)
    assert bootstrap_ci(max_gap, x, x, paired=False, interval="percentile", seed=0)[1] > 0


def test_effect_size_ci_contains_estimate():
    rng = np.random.default_rng(4)
    a, b = rng.normal(1, 1, 25), rng.normal(0, 1, 25)
    low, high = bootstrap_ci(hedges_g, a, b, seed=0)
    assert low < hedges_g(a, b) < high
    low, high = bootstrap_ci(cohens_dz, a, b, paired=True, seed=0)
    assert low < cohens_dz(a, b) < high


def test_nan_statistic_gives_nan_interval():
    low, high = bootstrap_ci(lambda x: float("nan"), [1.0, 2.0, 3.0])
    assert np.isnan(low)
    assert np.isnan(high)


@pytest.mark.parametrize(
    ("args", "kwargs", "match"),
    [
        ((), {}, "At least one sample"),
        (([],), {}, "empty"),
        (([1, 2], [1, 2, 3]), {"paired": True}, "same length"),
        (([1, 2],), {"interval": "magic"}, "Unknown interval"),
        (([1, 2],), {"level": 1.0}, "level"),
    ],
)
def test_invalid_arguments(args, kwargs, match):
    with pytest.raises(ValueError, match=match):
        bootstrap_ci(np.mean, *args, **kwargs)


def _symmetric_draws(n=1999):
    """Draws exactly symmetric around 0, so percentile and basic intervals coincide."""
    half = np.random.default_rng(0).normal(size=n // 2)
    return np.concatenate([half, -half, [0.0]])


# -- Draws ------------------------------------------------------------------------------


def test_draws_are_seeded_and_keep_pairs_together():
    y = np.random.default_rng(0).normal(size=25)
    draws = bootstrap_draws(
        lambda a, b: mean_diff(a, b, paired=True), y + 1.0, y, paired=True, n_boot=200, seed=0
    )
    np.testing.assert_allclose(draws, 1.0)
    again = bootstrap_draws(np.mean, y, n_boot=50, seed=4)
    np.testing.assert_array_equal(again, bootstrap_draws(np.mean, y, n_boot=50, seed=4))
    assert again.shape == (50,)


def test_draws_keep_nan_values():
    draws = bootstrap_draws(lambda x: float("nan") if x[0] > 1 else 1.0, [1.0, 2.0], n_boot=40, seed=0)
    assert np.isnan(draws).any()
    assert not np.isnan(draws).all()


def test_draws_need_at_least_one_resample():
    with pytest.raises(ValueError, match="n_boot"):
        bootstrap_draws(np.mean, [1.0, 2.0], n_boot=0)


# -- Intervals ----------------------------------------------------------------------------


def test_percentile_interval_handles_infinite_and_nan_draws():
    draws = np.r_[np.linspace(1, 5, 90), np.full(10, np.inf), [np.nan]]
    low, high = bootstrap_interval(draws)
    assert np.isfinite(low)
    assert high == np.inf
    assert np.isnan(bootstrap_interval([np.nan, np.nan])).all()


def test_basic_is_the_reflected_percentile_interval():
    rng = np.random.default_rng(3)
    draws, est = rng.gamma(2.0, 1.0, size=1999), 1.0
    low, high = bootstrap_interval(2 * est - draws)
    assert bootstrap_interval(draws, est, interval="basic") == pytest.approx((low, high))


def test_basic_and_percentile_move_opposite_ways_when_draws_are_shifted():
    est, b = 1.3, 0.4
    centered = bootstrap_interval(est + _symmetric_draws(), est)
    assert bootstrap_interval(est + _symmetric_draws(), est, interval="basic") == pytest.approx(centered)
    shifted = est + _symmetric_draws() - b
    assert bootstrap_interval(shifted, est) == pytest.approx((centered[0] - b, centered[1] - b))
    assert bootstrap_interval(shifted, est, interval="basic") == pytest.approx(
        (centered[0] + b, centered[1] + b)
    )


def test_bca_matches_scipy():
    rng = np.random.default_rng(1)
    x = rng.lognormal(size=25)
    ours = bootstrap_ci(np.mean, x, interval="bca", n_boot=20_000, seed=2)
    ref = stats.bootstrap((x,), np.mean, method="BCa", n_resamples=20_000, random_state=3)
    tol = 0.05 * ref.standard_error
    assert ours == pytest.approx((ref.confidence_interval.low, ref.confidence_interval.high), abs=tol)


def test_bca_without_bias_or_acceleration_is_percentile():
    draws = 0.7 + _symmetric_draws()
    assert bootstrap_interval(draws, 0.7, interval="bca") == pytest.approx(bootstrap_interval(draws))


def test_bca_warns_at_the_extreme_draws():
    draws = np.concatenate([np.full(195, -1.0), np.linspace(0.1, 1, 5)])
    with pytest.warns(RuntimeWarning, match="extreme draw"):
        bootstrap_interval(draws, 0.0, interval="bca")
    with pytest.warns(RuntimeWarning, match="one side"):
        assert np.isnan(bootstrap_interval(np.ones(10), 0.0, interval="bca")).all()


def test_precomputed_draws_are_read_as_given():
    draws = np.linspace(0, 3, 1001)
    assert bootstrap_ci(np.mean, [1.0, 2.0], interval="percentile", draws=draws) == pytest.approx(
        (0.075, 2.925)
    )
    # BCa on given draws defaults to no acceleration (the bias-corrected interval)
    expected = bootstrap_interval(draws, 1.5, interval="bca")
    assert bootstrap_ci(np.mean, [1.0, 2.0], draws=draws) == pytest.approx(expected)


def test_interval_needs_the_estimate_for_basic_and_bca():
    with pytest.raises(ValueError, match="Pass `estimate`"):
        bootstrap_interval([1.0, 2.0], interval="basic")
    with pytest.raises(ValueError, match="Pass `estimate`"):
        bootstrap_pvalue([1.0, 2.0], interval="bca")


# -- p-values -----------------------------------------------------------------------------


def test_pvalue_counts_draws_beyond_the_null_with_plus_one():
    draws = np.arange(1.0, 100.0)  # 99 draws, all above 0
    assert bootstrap_pvalue(draws, 0.0, "greater") == pytest.approx(1 / 100)
    assert bootstrap_pvalue(draws, 0.0) == pytest.approx(2 / 100)
    assert bootstrap_pvalue(draws, 0.0, "less") == pytest.approx(1.0)
    assert bootstrap_pvalue(np.linspace(-1, 1, 101), 0.0) == pytest.approx(1.0)
    assert np.isnan(bootstrap_pvalue([np.nan, np.nan]))


@pytest.mark.parametrize("interval", ["percentile", "basic", "bca"])
def test_pvalue_below_alpha_exactly_when_the_interval_excludes_the_null(interval):
    rng = np.random.default_rng(4)
    x = rng.lognormal(size=30)
    draws = bootstrap_draws(np.mean, x, n_boot=4000, seed=0)
    est = x.mean()
    accel = jackknife_acceleration(*jackknife_values(np.mean, x)) if interval == "bca" else 0.0
    low, high = bootstrap_interval(draws, est, 0.95, interval, accel)
    gap = 2 * np.max(np.diff(np.sort(draws)))
    for null in np.linspace(low - 0.5, high + 0.5, 61):
        if min(abs(null - low), abs(null - high)) < gap:
            continue  # quantile rounding at the very interval ends
        p = bootstrap_pvalue(draws, null, interval=interval, estimate=est, acceleration=accel)
        assert (p < 0.05) == (null < low or null > high), null


def test_bca_pvalue_without_bias_or_acceleration_is_percentile():
    draws = 0.7 + _symmetric_draws()
    for null in (0.0, 0.3, 1.5):
        assert bootstrap_pvalue(draws, null, interval="bca", estimate=0.7) == pytest.approx(
            bootstrap_pvalue(draws, null)
        )


def test_pvalue_unknown_alternative():
    with pytest.raises(ValueError, match="Unknown alternative"):
        bootstrap_pvalue([1.0], alternative="bigger")


# -- Diagnostics and jackknife ---------------------------------------------------------------


def test_bias_diagnostics_on_shifted_draws():
    draws = 1.3 + _symmetric_draws() - 0.4
    out = bootstrap_bias(draws, 1.3)
    assert out["bias"] == pytest.approx(-0.4)
    assert out["se"] == pytest.approx(np.std(draws, ddof=1))
    assert out["bias_se_ratio"] == pytest.approx(-0.4 / out["se"])
    assert out["z0"] > 0  # most draws below the estimate
    assert bootstrap_bias(1.3 + _symmetric_draws(), 1.3)["z0"] == pytest.approx(0.0)
    assert np.isnan(bootstrap_bias([1.0], 0.0)["se"])


def test_jackknife_acceleration_matches_the_textbook_formula():
    x = np.random.default_rng(1).lognormal(size=25)
    jack = np.array([np.delete(x, i).mean() for i in range(x.size)])
    u = jack.mean() - jack
    expected = np.sum(u**3) / (6 * np.sum(u**2) ** 1.5)
    assert jackknife_acceleration(*jackknife_values(np.mean, x)) == pytest.approx(expected)
    assert jackknife_acceleration(jack) == pytest.approx(expected)  # from given values


def test_jackknife_acceleration_of_a_symmetric_sample_is_zero():
    x = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
    assert jackknife_acceleration(*jackknife_values(np.mean, x)) == pytest.approx(0.0, abs=1e-12)
    assert jackknife_acceleration([1.0, 1.0, 1.0]) == 0.0


def test_jackknife_values_shape():
    a, b = np.arange(5.0), np.arange(3.0)
    assert [v.size for v in jackknife_values(lambda s, t: s.mean() - t.mean(), a, b)] == [5, 3]
    assert [v.size for v in jackknife_values(lambda s, t: s.mean() - t.mean(), a, a, paired=True)] == [5]
