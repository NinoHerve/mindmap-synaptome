import numpy as np
import pytest

from synaptome.engine import effective_sample_size


def _ar1(n, phi, seed):
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal()
    return x


def test_white_noise_keeps_nearly_full_n():
    x = np.random.default_rng(0).normal(size=500)
    assert effective_sample_size(x) > 0.8 * 500


def test_strong_autocorrelation_shrinks_n():
    x = _ar1(500, phi=0.9, seed=1)
    # theory for AR(1): n * (1 - phi) / (1 + phi) ~ 26
    assert effective_sample_size(x) < 0.3 * 500


def test_more_correlation_means_smaller_n_eff():
    assert effective_sample_size(_ar1(400, 0.9, 2)) < effective_sample_size(_ar1(400, 0.5, 2))


def test_result_is_clipped_to_valid_range():
    x = _ar1(200, 0.95, 3)
    n_eff = effective_sample_size(x)
    assert 1.0 <= n_eff <= 200


def test_max_lag_limits_the_sum():
    x = _ar1(400, 0.9, 4)
    assert effective_sample_size(x, max_lag=1) > effective_sample_size(x)


@pytest.mark.parametrize(("x", "expected"), [([], 1.0), ([3.0], 1.0), ([2.0, 2.0, 2.0], 3.0)])
def test_degenerate_inputs(x, expected):
    assert effective_sample_size(x) == expected


def test_nans_are_dropped():
    x = np.random.default_rng(5).normal(size=100)
    assert effective_sample_size(np.append(x, np.nan)) == effective_sample_size(x)
