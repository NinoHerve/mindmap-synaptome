"""
Analytic confidence intervals: t (optionally with an effective sample size), Welch, signed-rank and
Mann-Whitney (Hodges-Lehmann), exact binomial (median), Wilson, Newcombe, odds ratio.

Every function returns `(low, high)`. NaNs are dropped first (pairwise for matched data). An interval
is `(nan, nan)` when the sample is too small to reach the requested `level` at all, rather than an
error, so one small group never aborts a batch.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from . import effect_sizes as es

__all__ = [
    "binomial_median_interval",
    "mann_whitney_interval",
    "newcombe_interval",
    "odds_ratio_interval",
    "signed_rank_interval",
    "t_interval",
    "welch_interval",
    "wilson_interval",
]

#: Largest n for which the signed-rank null distribution is computed exactly; above, normal approximation.
_MAX_EXACT_SIGNED_RANK = 200

_NAN_INTERVAL = (float("nan"), float("nan"))


def _check_level(level: float) -> float:
    if not 0 < level < 1:
        raise ValueError(f"`level` must be in (0, 1), got {level}. Use e.g. level=0.95 for a 95% interval.")
    return 1 - level


def _order_stat_interval(sorted_values: np.ndarray, k: int) -> tuple[float, float]:
    """The k-th smallest and k-th largest values, or NaNs when `k < 1` (sample too small)."""
    if k < 1:
        return _NAN_INTERVAL
    return float(sorted_values[k - 1]), float(sorted_values[sorted_values.size - k])


def _normal_rank_depth(mean: float, var: float, alpha: float) -> int:
    """Normal approximation of the order-statistic depth, with continuity correction."""
    z = stats.norm.ppf(1 - alpha / 2)
    return int(np.floor(mean - z * np.sqrt(var) + 0.5))


def _signed_rank_cdf(n: int) -> np.ndarray:
    """Exact null CDF of the signed-rank statistic T+ for n untied nonzero values, at T+ = 0..n(n+1)/2."""
    pmf = np.zeros(n * (n + 1) // 2 + 1)
    pmf[0] = 1.0
    for i in range(1, n + 1):
        shifted = np.zeros_like(pmf)
        shifted[i:] = pmf[:-i]
        pmf = 0.5 * (pmf + shifted)
    return np.cumsum(pmf)


def _wilson(k: int, n: int, alpha: float) -> tuple[float, float]:
    if n == 0:
        return _NAN_INTERVAL
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(center - half), float(center + half)


def t_interval(x: ArrayLike, level: float = 0.95, n_eff: float | None = None) -> tuple[float, float]:
    """
    Student t interval for the mean of one sample (or of paired differences):
    `mean ± t(1 - alpha/2, df) * sd / sqrt(n)`, `df = n - 1`.

    Parameters
    ----------
    x: array-like
        One sample, or the differences of matched pairs.

    level: float, optional
        Confidence level (default 0.95).

    n_eff: float, optional
        An effective sample size (see `effective_sample_size`) for a serially correlated series: used
        instead of `n` in the standard error, with `df = max(n_eff - 1, 1)`.

    Returns
    -------
    (low, high): tuple[float, float]
        NaNs with fewer than 2 values.
    """
    alpha = _check_level(level)
    x = es._clean(x)
    if x.size < 2:
        return _NAN_INTERVAL
    n_used = x.size if n_eff is None else n_eff
    df = x.size - 1 if n_eff is None else max(n_eff - 1, 1.0)
    half = stats.t.ppf(1 - alpha / 2, df) * x.std(ddof=1) / np.sqrt(n_used)
    return float(x.mean() - half), float(x.mean() + half)


def welch_interval(a: ArrayLike, b: ArrayLike, level: float = 0.95) -> tuple[float, float]:
    """
    Welch interval for the difference of means of two independent samples, `mean(a) - mean(b)`, with
    Welch-Satterthwaite degrees of freedom (no equal-variance assumption).

    Returns
    -------
    (low, high): tuple[float, float]
        NaNs if either sample has fewer than 2 values.
    """
    alpha = _check_level(level)
    a, b = es._clean(a), es._clean(b)
    if a.size < 2 or b.size < 2:
        return _NAN_INTERVAL
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    se = np.sqrt(va + vb)
    m = a.mean() - b.mean()
    if se == 0:
        return float(m), float(m)
    df = (va + vb) ** 2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1))
    half = stats.t.ppf(1 - alpha / 2, df) * se
    return float(m - half), float(m + half)


def signed_rank_interval(x: ArrayLike, level: float = 0.95) -> tuple[float, float]:
    """
    Distribution-free interval for the one-sample (or paired-difference) Hodges-Lehmann estimate:
    order statistics of the sorted Walsh averages, at the depth given by the signed-rank null
    distribution -- exact for n <= 200, normal approximation above (Hollander & Wolfe). No correction
    for ties or serial correlation.

    Returns
    -------
    (low, high): tuple[float, float]
        NaNs when the sample is too small for `level` (e.g. n < 6 at 95%).
    """
    alpha = _check_level(level)
    d = es._clean(x)
    if d.size == 0:
        return _NAN_INTERVAL
    n = d.size
    walsh = es._walsh_averages(d)
    if n <= _MAX_EXACT_SIGNED_RANK:
        k = int(np.searchsorted(_signed_rank_cdf(n), alpha / 2, side="right"))
    else:
        k = _normal_rank_depth(walsh.size / 2, n * (n + 1) * (2 * n + 1) / 24, alpha)
    return _order_stat_interval(walsh, k)


def mann_whitney_interval(a: ArrayLike, b: ArrayLike, level: float = 0.95) -> tuple[float, float]:
    """
    Interval for the two-sample Hodges-Lehmann shift `median(a_i - b_j)`: order statistics of the
    sorted pairwise differences at the depth given by the normal approximation of the Mann-Whitney U
    null distribution. No correction for ties.

    Returns
    -------
    (low, high): tuple[float, float]
        NaNs when the samples are too small for `level`.
    """
    alpha = _check_level(level)
    a, b = es._clean(a), es._clean(b)
    if a.size == 0 or b.size == 0:
        return _NAN_INTERVAL
    diffs = es._pairwise_differences(a, b)
    k = _normal_rank_depth(diffs.size / 2, a.size * b.size * (a.size + b.size + 1) / 12, alpha)
    return _order_stat_interval(diffs, k)


def binomial_median_interval(x: ArrayLike, level: float = 0.95) -> tuple[float, float]:
    """
    Exact distribution-free interval for the median: the k-th smallest and k-th largest values, with
    `k` from the Binomial(n, 1/2) distribution of the number of values below the median. Its coverage
    is at least `level`.

    Returns
    -------
    (low, high): tuple[float, float]
        NaNs when the sample is too small for `level` (n < 6 at 95%).
    """
    alpha = _check_level(level)
    x = np.sort(es._clean(x))
    if x.size == 0:
        return _NAN_INTERVAL
    # Largest k with P(B <= k - 1) <= alpha / 2.
    k = int(stats.binom.ppf(alpha / 2, x.size, 0.5))
    if stats.binom.cdf(k, x.size, 0.5) <= alpha / 2:
        k += 1
    return _order_stat_interval(x, k)


def wilson_interval(x: ArrayLike, level: float = 0.95) -> tuple[float, float]:
    """
    Wilson score interval for the proportion of 1s in a 0/1 sample (Wilson, 1927). Stays within [0, 1]
    and keeps close to nominal coverage at small n.

    Returns
    -------
    (low, high): tuple[float, float]
        NaNs for an empty sample; raises on values other than 0, 1 and NaN.
    """
    alpha = _check_level(level)
    x = es._clean(x)
    es._check_binary(x)
    return _wilson(int(x.sum()), int(x.size), alpha)


def newcombe_interval(x: ArrayLike, y: ArrayLike, level: float = 0.95) -> tuple[float, float]:
    """
    Newcombe's hybrid score interval for the difference of two paired proportions,
    `mean(x) - mean(y)` for matched 0/1 samples (Newcombe, 1998, method 10): a Wilson interval for each
    proportion, combined with a correction `phi` for their correlation.

    Returns
    -------
    (low, high): tuple[float, float]
        NaNs without complete pairs; raises on values other than 0, 1 and NaN.
    """
    alpha = _check_level(level)
    x, y = es._clean_pairs(x, y)
    es._check_binary(x, y)
    n = x.size
    if n == 0:
        return _NAN_INTERVAL
    a = int(np.sum((x == 1) & (y == 1)))
    b = int(np.sum((x == 1) & (y == 0)))
    c = int(np.sum((x == 0) & (y == 1)))
    d = n - a - b - c
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = _wilson(a + b, n, alpha)
    l2, u2 = _wilson(a + c, n, alpha)
    margins = (a + b) * (c + d) * (a + c) * (b + d)
    if margins == 0:
        phi = 0.0
    else:
        num = a * d - b * c
        phi = (max(num - n / 2, 0.0) if num > 0 else num) / np.sqrt(margins)
    diff = p1 - p2
    low = diff - np.sqrt(max((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2, 0.0))
    high = diff + np.sqrt(max((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2, 0.0))
    return float(max(low, -1.0)), float(min(high, 1.0))


def odds_ratio_interval(x: ArrayLike, y: ArrayLike, level: float = 0.95) -> tuple[float, float]:
    """
    Exact interval for the conditional odds ratio `b / c` of matched 0/1 samples (see `odds_ratio`):
    the Clopper-Pearson interval of `b / (b + c)`, the share of discordant pairs favouring `x`, mapped
    through `p / (1 - p)` (Breslow & Day, 1980).

    Returns
    -------
    (low, high): tuple[float, float]
        NaNs without discordant pairs; the upper bound is `inf` when `c = 0`.
    """
    alpha = _check_level(level)
    b, c, _ = es._discordant(x, y)
    if b + c == 0:
        return _NAN_INTERVAL
    ci = stats.binomtest(b, b + c).proportion_ci(confidence_level=1 - alpha, method="exact")

    def to_odds(p: float) -> float:
        return float(p / (1 - p)) if p < 1 else float("inf")

    return to_odds(ci.low), to_odds(ci.high)
