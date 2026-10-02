import numpy as np
import pytest
from scipy import stats

from synaptome.stats import bootstrap_ci, cohens_dz, hedges_g


@pytest.fixture
def normal_sample():
    return np.random.default_rng(0).normal(10.0, 2.0, size=60)


def _t_interval(x, confidence=0.95):
    half = stats.t.ppf(0.5 + confidence / 2, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
    return x.mean() - half, x.mean() + half


@pytest.mark.parametrize("method", ["percentile", "bca"])
def test_mean_ci_close_to_t_interval(normal_sample, method):
    low, high = bootstrap_ci(np.mean, normal_sample, method=method, n_resamples=4000, seed=1)
    t_low, t_high = _t_interval(normal_sample)
    width = t_high - t_low
    assert low == pytest.approx(t_low, abs=0.15 * width)
    assert high == pytest.approx(t_high, abs=0.15 * width)
    assert low < normal_sample.mean() < high


def test_seed_makes_it_reproducible(normal_sample):
    assert bootstrap_ci(np.mean, normal_sample, seed=3) == bootstrap_ci(np.mean, normal_sample, seed=3)


def test_wider_with_higher_confidence(normal_sample):
    low90, high90 = bootstrap_ci(np.mean, normal_sample, confidence=0.90, seed=0)
    low99, high99 = bootstrap_ci(np.mean, normal_sample, confidence=0.99, seed=0)
    assert low99 < low90 < high90 < high99


def test_paired_keeps_pairs_together():
    x = np.random.default_rng(2).normal(size=30)

    def max_gap(a, b):
        return float(np.max(np.abs(a - b)))

    assert bootstrap_ci(max_gap, x, x, paired=True, seed=0) == (0.0, 0.0)
    assert bootstrap_ci(max_gap, x, x, paired=False, method="percentile", seed=0)[1] > 0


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
        (([1, 2],), {"method": "magic"}, "Unknown method"),
        (([1, 2],), {"confidence": 1.0}, "confidence"),
    ],
)
def test_invalid_arguments(args, kwargs, match):
    with pytest.raises(ValueError, match=match):
        bootstrap_ci(np.mean, *args, **kwargs)
