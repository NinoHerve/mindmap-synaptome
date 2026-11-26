import itertools

import numpy as np
import pytest
from scipy import stats

from synaptome.engine import ClusterStatResult, cluster_permutation

# Four units, four coordinates, a strong positive difference at coordinates 1-2 only.
TINY = np.array(
    [
        [0.1, 2.0, 2.2, 0.0],
        [-0.2, 2.1, 1.9, 0.3],
        [0.3, 1.8, 2.1, -0.1],
        [0.0, 2.2, 2.0, 0.2],
    ]
)


def _reference_max_mass(t, threshold):
    """Largest |cluster mass| by a plain loop over the coordinates."""
    best, run, sign = 0.0, 0.0, 0
    for value in t:
        s = 1 if value > threshold else (-1 if value < -threshold else 0)
        run = run + value if s != 0 and s == sign else (value if s != 0 else 0.0)
        sign = s
        best = max(best, abs(run))
    return best


def test_paired_exact_enumeration_matches_brute_force():
    res = cluster_permutation(TINY, np.zeros_like(TINY), n_permutations=100)
    assert res.exact
    assert res.n_permutations == 16
    assert res.clusters == ((1, 3),)
    threshold = stats.t.ppf(0.975, 3)
    assert res.threshold == pytest.approx(threshold)
    t_obs = stats.ttest_1samp(TINY, 0.0).statistic
    np.testing.assert_allclose(res.t_obs, t_obs)
    assert res.masses == pytest.approx([t_obs[1] + t_obs[2]])
    null = [
        _reference_max_mass(stats.ttest_1samp(np.array(signs)[:, None] * TINY, 0.0).statistic, threshold)
        for signs in itertools.product([-1, 1], repeat=4)
    ]
    np.testing.assert_allclose(np.sort(res.null), np.sort(null))
    # only the identity and the all-flipped labelling reach the observed mass
    assert res.p_values == pytest.approx([2 / 16])


def test_independent_exact_enumeration_matches_brute_force():
    a = TINY[:3] + 1.0
    b = TINY[1:] * 0.1
    res = cluster_permutation(a, b, paired=False, n_permutations=100)
    assert res.exact
    assert res.n_permutations == 20  # C(6, 3)
    assert res.group_sizes == (3, 3)
    np.testing.assert_allclose(res.t_obs, stats.ttest_ind(a, b).statistic)
    pooled = np.vstack([a, b])
    threshold = stats.t.ppf(0.975, 4)
    null = []
    for idx in itertools.combinations(range(6), 3):
        mask = np.isin(np.arange(6), idx)
        null.append(_reference_max_mass(stats.ttest_ind(pooled[mask], pooled[~mask]).statistic, threshold))
    np.testing.assert_allclose(np.sort(res.null), np.sort(null))
    observed = _reference_max_mass(res.t_obs, threshold)
    assert res.p_values.min() == pytest.approx(np.mean(np.array(null) >= observed - 1e-12))


def _curves(effect, seed, n=20, n_coords=40):
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(n, n_coords + 4))
    smooth = np.stack([np.convolve(row, np.ones(5) / 5, mode="valid") for row in noise])
    bump = np.zeros(n_coords)
    bump[15:25] = effect
    return smooth + bump


def test_planted_paired_effect_is_found():
    x, y = _curves(0.8, seed=1), _curves(0.0, seed=2)
    res = cluster_permutation(x, y, n_permutations=500, seed=0)
    assert not res.exact
    significant = [c for c, p in zip(res.clusters, res.p_values, strict=True) if p < 0.05]
    assert len(significant) == 1
    start, stop = significant[0]
    assert start <= 20 < stop
    assert res.masses[res.p_values < 0.05][0] > 0


def test_null_effect_gives_no_significant_cluster():
    for seed in range(3):
        x, y = _curves(0.0, seed=10 + seed), _curves(0.0, seed=20 + seed)
        assert (cluster_permutation(x, y, n_permutations=300, seed=seed).p_values >= 0.05).all()
        assert (cluster_permutation(x, y, paired=False, n_permutations=300, seed=seed).p_values >= 0.05).all()


def test_planted_independent_effect_is_found():
    a, b = _curves(1.2, seed=3, n=15), _curves(0.0, seed=4, n=18)
    res = cluster_permutation(a, b, paired=False, n_permutations=500, seed=0)
    assert (res.p_values < 0.05).any()
    assert res.group_sizes == (15, 18)


def test_one_tailed_tests_look_one_way():
    x, y = _curves(-0.8, seed=1), _curves(0.0, seed=2)
    assert cluster_permutation(x, y, tail=1, n_permutations=200, seed=0).clusters == ()
    lower = cluster_permutation(x, y, tail=-1, n_permutations=200, seed=0)
    assert (lower.p_values < 0.05).any()
    assert lower.threshold == pytest.approx(stats.t.ppf(0.95, 19))


def test_seeded_and_reproducible():
    x, y = _curves(0.5, seed=5), _curves(0.0, seed=6)
    first = cluster_permutation(x, y, n_permutations=200, seed=7)
    np.testing.assert_array_equal(first.null, cluster_permutation(x, y, n_permutations=200, seed=7).null)


def test_rows_with_nan_are_dropped():
    x, y = TINY.copy(), np.zeros_like(TINY)
    x = np.vstack([x, [np.nan, 1.0, 1.0, 1.0]])
    y = np.vstack([y, np.zeros(4)])
    res = cluster_permutation(x, y, n_permutations=100)
    assert res.n == 4
    np.testing.assert_allclose(res.t_obs, stats.ttest_1samp(TINY, 0.0).statistic)


def test_no_spread_gives_infinite_t_and_no_difference_gives_zero():
    d = np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    res = cluster_permutation(d, np.zeros_like(d), n_permutations=100)
    assert res.t_obs[0] == 0.0
    assert res.t_obs[1] == np.inf
    assert isinstance(res, ClusterStatResult)


@pytest.mark.parametrize(
    ("args", "kwargs", "match"),
    [
        ((np.zeros(4), np.zeros(4)), {}, "must be 2-D"),
        ((np.zeros((3, 4)), np.zeros((3, 5))), {}, "same number of coordinates"),
        ((np.zeros((3, 4)), np.zeros((2, 4))), {}, "same shape"),
        ((np.zeros((1, 4)), np.zeros((1, 4))), {}, "at least 2 complete units"),
        ((np.zeros((1, 4)), np.zeros((1, 4))), {"paired": False}, "3 in total"),
        ((TINY, TINY), {"tail": 2}, "Unknown tail"),
        ((TINY, TINY), {"cluster_alpha": 1.5}, "cluster_alpha"),
        ((TINY, TINY), {"n_permutations": 0}, "n_permutations"),
    ],
)
def test_guard_rails(args, kwargs, match):
    with pytest.raises(ValueError, match=match):
        cluster_permutation(*args, **kwargs)
