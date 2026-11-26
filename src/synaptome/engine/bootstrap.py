"""
Bootstrap for any statistic (typically an estimator or effect size): draws, intervals read from them
(percentile, basic, BCa), the p-value that matches each interval, bias diagnostics, and the jackknife
acceleration.

The pieces work on plain draws, so draws computed elsewhere (e.g. resampled upstream and stored with
the data) go through the same intervals and p-values as draws made here.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

__all__ = [
    "BOOTSTRAP_INTERVALS",
    "bootstrap_bias",
    "bootstrap_ci",
    "bootstrap_draws",
    "bootstrap_interval",
    "bootstrap_pvalue",
    "jackknife_acceleration",
    "jackknife_values",
]

#: How an interval is read from the draws -- see `bootstrap_interval`.
BOOTSTRAP_INTERVALS = ("percentile", "basic", "bca")
ALTERNATIVES = ("two-sided", "greater", "less")


def _check_samples(samples: tuple[ArrayLike, ...], paired: bool) -> list[np.ndarray]:
    if not samples:
        raise ValueError("At least one sample is required.")
    samples = [np.asarray(s, dtype=float).ravel() for s in samples]
    if any(s.size == 0 for s in samples):
        raise ValueError("Samples must not be empty.")
    if paired and len({s.size for s in samples}) > 1:
        raise ValueError(
            f"Paired samples must all have the same length, got {[s.size for s in samples]}. "
            "Pass paired=False for independent samples."
        )
    return samples


def _check_interval(interval: str) -> None:
    if interval not in BOOTSTRAP_INTERVALS:
        raise ValueError(f"Unknown interval {interval!r}. Choose from {list(BOOTSTRAP_INTERVALS)}.")


def _check_level(level: float) -> float:
    if not 0 < level < 1:
        raise ValueError(f"`level` must be in (0, 1), got {level}. Use e.g. level=0.95 for a 95% interval.")
    return 1 - level


def _valid(draws: ArrayLike) -> np.ndarray:
    draws = np.asarray(draws, dtype=float).ravel()
    return draws[~np.isnan(draws)]


def bootstrap_draws(
    statistic: Callable[..., float],
    *samples: ArrayLike,
    paired: bool = False,
    n_boot: int = 2000,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """
    The bootstrap distribution of `statistic(*samples)`: its value on `n_boot` resamples drawn with
    replacement.

    !!! note "Technical details"
        With `paired=True` every sample is resampled with the *same* indices, so pairs stay together
        (all samples must have the same length). Otherwise each sample is resampled on its own, keeping
        its size. NaNs in the samples are *not* dropped here: `statistic` decides (every function in
        `synaptome.engine` drops them).

    Parameters
    ----------
    statistic: callable
        Called as `statistic(*resampled_samples)`, must return a float.

    *samples: array-like
        One or more 1-D samples.

    paired: bool, optional
        Resample all samples together (default False).

    n_boot: int, optional
        Number of resamples (default 2000).

    seed: int | np.random.Generator, optional
        For reproducible draws; a Generator is used as-is.

    Returns
    -------
    np.ndarray of shape (n_boot,)
        NaN where `statistic` has no value on a resample.
    """
    samples = _check_samples(samples, paired)
    if n_boot < 1:
        raise ValueError(f"`n_boot` must be at least 1, got {n_boot}.")
    rng = np.random.default_rng(seed)
    draws = np.empty(int(n_boot))
    for i in range(draws.size):
        if paired:
            idx = rng.integers(0, samples[0].size, samples[0].size)
            resampled = [s[idx] for s in samples]
        else:
            resampled = [s[rng.integers(0, s.size, s.size)] for s in samples]
        draws[i] = statistic(*resampled)
    return draws


def jackknife_values(
    statistic: Callable[..., float], *samples: ArrayLike, paired: bool = False
) -> list[np.ndarray]:
    """
    Leave-one-out values of `statistic(*samples)`, one array per resampled unit set: a single array when
    `paired=True` (each pair left out in turn) or with one sample, otherwise one array per sample (each
    of its values left out in turn, the other samples kept whole).

    Returns
    -------
    list[np.ndarray]
        Input to `jackknife_acceleration`.
    """
    samples = _check_samples(samples, paired)
    if paired:
        n = samples[0].size
        return [np.array([statistic(*[np.delete(s, i) for s in samples]) for i in range(n)], dtype=float)]
    out = []
    for j, s in enumerate(samples):
        values = [
            statistic(*[np.delete(t, i) if k == j else t for k, t in enumerate(samples)])
            for i in range(s.size)
        ]
        out.append(np.array(values, dtype=float))
    return out


def jackknife_acceleration(*values: ArrayLike) -> float:
    """
    BCa acceleration from leave-one-out values (see `jackknife_values`), one array per resampled unit
    set: the skewness of the jackknife influence values (Efron, 1987), in the multi-sample form
    `scipy.stats.bootstrap` uses. Works on values computed elsewhere too.

    Returns
    -------
    float
        0 without spread. NaN values are ignored.
    """
    num = den = 0.0
    for v in values:
        v = _valid(v)
        n = v.size
        if n < 2:
            continue
        u = (n - 1) * (v.mean() - v)
        num += np.sum(u**3) / n**3
        den += np.sum(u**2) / n**2
    return float(num / (6 * den**1.5)) if den > 0 else 0.0


def _bias_correction(draws: np.ndarray, estimate: float) -> float:
    """`z0 = Phi^-1(share of draws below the estimate)`, draws equal to it counting half."""
    if draws.size == 0 or not np.isfinite(estimate):
        return float("nan")
    share = (np.sum(draws < estimate) + 0.5 * np.sum(draws == estimate)) / draws.size
    return float(stats.norm.ppf(share))


def _bca_levels(levels: np.ndarray, z0: float, acceleration: float) -> np.ndarray:
    """The quantile levels the BCa interval reads instead of the nominal `levels`."""
    z = z0 + stats.norm.ppf(levels)
    return stats.norm.cdf(z0 + z / (1 - acceleration * z))


def _bca_tail(share: float, z0: float, acceleration: float) -> float:
    """Inverts `_bca_levels`: the nominal level whose adjusted level is `share`."""
    w = stats.norm.ppf(share) - z0
    if np.isinf(w):
        return 0.0 if w < 0 else 1.0
    d = 1 + acceleration * w
    if d <= 0:
        return 0.0 if w < 0 else 1.0
    return float(stats.norm.cdf(w / d - z0))


def _percentile(draws: np.ndarray, alpha: float) -> tuple[float, float]:
    if draws.size == 0:
        return float("nan"), float("nan")
    low = np.quantile(draws, alpha / 2, method="lower")
    high = np.quantile(draws, 1 - alpha / 2, method="higher")
    return float(low), float(high)


def bootstrap_interval(
    draws: ArrayLike,
    estimate: float | None = None,
    level: float = 0.95,
    interval: str = "percentile",
    acceleration: float = 0.0,
) -> tuple[float, float]:
    """
    Confidence interval read from bootstrap draws.

    - `"percentile"`: the `alpha/2` and `1 - alpha/2` quantiles of the draws.
    - `"basic"`: `[2 * estimate - q_high, 2 * estimate - q_low]`, the percentile interval of the draws
      reflected around the estimate.
    - `"bca"`: the quantiles at the levels `Phi(z0 + (z0 + z) / (1 - a (z0 + z)))`, with the bias
      correction `z0` (see `bootstrap_bias`) and the `acceleration` `a` (0 gives the bias-corrected
      "BC" interval).

    !!! note "Technical details"
        The percentile interval assumes the draws are median-unbiased; if they lean away from the
        estimate, it lands about twice the bias off. The basic interval corrects for that bias
        (Davison & Hinkley, 1997, ch. 5); BCa corrects for the bias and for a skew that changes with
        the parameter (Efron & Tibshirani, 1993, ch. 14). Basic and BCa suit unbounded, additive
        quantities only (a reflected odds ratio can be negative). Quantiles are order statistics (the
        draw just below / above), so infinite draws stay well defined. BCa warns (`RuntimeWarning`) when
        an adjusted level falls outside `[1/n, 1 - 1/n]` for `n` draws, where that end is just the
        extreme draw, and when every draw lies on one side of the estimate.

    Parameters
    ----------
    draws: array-like
        The bootstrap distribution; NaN draws are ignored.

    estimate: float, optional
        The point estimate; required for `"basic"` and `"bca"`.

    level: float, optional
        Confidence level (default 0.95).

    interval: str, optional
        `"percentile"` (default), `"basic"` or `"bca"`.

    acceleration: float, optional
        `"bca"` only (see `jackknife_acceleration`).

    Returns
    -------
    (low, high): tuple[float, float]
        NaNs without any valid draw (or, for BCa, when every draw lies on one side of the estimate).
    """
    alpha = _check_level(level)
    _check_interval(interval)
    if interval != "percentile" and estimate is None:
        raise ValueError(
            f"interval={interval!r} reads the draws against the point estimate. Pass `estimate`."
        )
    draws = _valid(draws)
    if interval == "percentile":
        return _percentile(draws, alpha)
    if interval == "basic":
        return _percentile(2 * float(estimate) - draws, alpha)
    z0 = _bias_correction(draws, float(estimate))
    if not np.isfinite(z0):
        if draws.size:
            warnings.warn(
                "Every bootstrap draw lies on one side of the estimate: the BCa interval is undefined. "
                "Use interval='percentile' or 'basic'.",
                RuntimeWarning,
                stacklevel=2,
            )
        return float("nan"), float("nan")
    low, high = _bca_levels(np.array([alpha / 2, 1 - alpha / 2]), z0, acceleration)
    n = draws.size
    if min(low, high) < 1 / n or max(low, high) > 1 - 1 / n:
        warnings.warn(
            f"The BCa-adjusted quantile levels ({low:.4g}, {high:.4g}) fall outside [1/n, 1 - 1/n] for "
            f"n={n} draws, so an interval end is just the extreme draw. Use more draws.",
            RuntimeWarning,
            stacklevel=2,
        )
    low, high = np.clip([low, high], 0.0, 1.0)
    return (
        float(np.quantile(draws, low, method="lower")),
        float(np.quantile(draws, high, method="higher")),
    )


def bootstrap_pvalue(
    draws: ArrayLike,
    null: float = 0.0,
    alternative: str = "two-sided",
    interval: str = "percentile",
    estimate: float | None = None,
    acceleration: float = 0.0,
) -> float:
    """
    The p-value that matches a bootstrap interval: the two-sided p is below `alpha` exactly when the
    `1 - alpha` interval of the same kind excludes `null` (up to quantile rounding), so the test and
    the interval never disagree.

    !!! note "Technical details"
        Percentile: `"greater"` (H1: the quantity is above `null`) is `(#{draw <= null} + 1) / (B + 1)`,
        `"less"` the mirror image, two-sided twice the smaller, capped at 1. Draws exactly at `null`
        count against H1. Basic: the same count on the reflected draws `2 * estimate - draw`. BCa: the
        share of draws beyond `null`, mapped back through the BCa adjustment. This resamples the
        observed data rather than data shifted to the null, the usual choice for interval inversion
        (Efron & Tibshirani, 1993, ch. 16). The smallest attainable two-sided p is `2 / (B + 1)`.

    Parameters
    ----------
    draws: array-like
        The bootstrap distribution; NaN draws are ignored.

    null: float, optional
        The value tested against (default 0).

    alternative: str, optional
        `"two-sided"` (default), `"greater"` or `"less"`.

    interval: str, optional
        The interval the p-value inverts: `"percentile"` (default), `"basic"` or `"bca"`.

    estimate: float, optional
        The point estimate; required for `"basic"` and `"bca"`.

    acceleration: float, optional
        `"bca"` only.

    Returns
    -------
    float
        NaN without any valid draw.
    """
    if alternative not in ALTERNATIVES:
        raise ValueError(f"Unknown alternative {alternative!r}. Choose from {list(ALTERNATIVES)}.")
    _check_interval(interval)
    if interval != "percentile" and estimate is None:
        raise ValueError(
            f"interval={interval!r} reads the draws against the point estimate. Pass `estimate`."
        )
    draws = _valid(draws)
    if interval == "basic":
        draws = 2 * float(estimate) - draws
    n = draws.size
    if n == 0:
        return float("nan")
    below = (np.sum(draws <= null) + 1) / (n + 1)
    above = (np.sum(draws >= null) + 1) / (n + 1)
    if interval == "bca":
        z0 = _bias_correction(draws, float(estimate))
        if not np.isfinite(z0):
            return float("nan")
        # A one-sided p is the level whose BCa interval end sits at `null`; the upper end is the lower
        # end of the mirrored draws (z0 -> -z0, a -> -a).
        below = max(_bca_tail(below, z0, acceleration), 1 / (n + 1))
        above = max(_bca_tail(above, -z0, -acceleration), 1 / (n + 1))
    if alternative == "greater":
        return float(below)
    if alternative == "less":
        return float(above)
    return float(min(1.0, 2 * min(below, above)))


def bootstrap_bias(draws: ArrayLike, estimate: float) -> dict[str, float]:
    """
    How far the bootstrap draws sit from the estimate.

    !!! note "Technical details"
        A bias above about a quarter of the standard error matters for the interval (Efron &
        Tibshirani, 1993, ch. 10): the percentile interval then lands about twice the bias off, towards
        where the draws lean. The basic and BCa intervals correct for it.

    Returns
    -------
    dict
        - `bias`: mean draw minus the estimate;
        - `se`: standard deviation of the draws (`ddof=1`);
        - `bias_se_ratio`: `bias / se`;
        - `z0`: the BCa bias correction, `Phi^-1` of the share of draws below the estimate (ties
          counting half): 0 when the draws are median-unbiased, `±inf` when all lie on one side.

        Infinite draws are left out of `bias` and `se`; entries are NaN without two finite draws.
    """
    draws = _valid(draws)
    finite = draws[np.isfinite(draws)]
    out = {
        "bias": float("nan"),
        "se": float("nan"),
        "bias_se_ratio": float("nan"),
        "z0": _bias_correction(draws, float(estimate)),
    }
    if finite.size >= 2 and np.isfinite(estimate):
        bias, se = float(finite.mean() - estimate), float(finite.std(ddof=1))
        out.update(bias=bias, se=se, bias_se_ratio=bias / se if se > 0 else float("nan"))
    return out


def bootstrap_ci(
    statistic: Callable[..., float],
    *samples: ArrayLike,
    paired: bool = False,
    level: float = 0.95,
    n_boot: int = 2000,
    interval: str = "bca",
    seed: int | np.random.Generator | None = None,
    draws: ArrayLike | None = None,
    acceleration: float | None = None,
) -> tuple[float, float]:
    """
    Bootstrap confidence interval of `statistic(*samples)` in one call: draws (`bootstrap_draws`), then
    the interval (`bootstrap_interval`).

    Example: `bootstrap_ci(hedges_g, a, b)` or `bootstrap_ci(cohens_dz, x, y, paired=True)`.

    Parameters
    ----------
    statistic: callable
        Called as `statistic(*samples)`, must return a float.

    *samples: array-like
        One or more 1-D samples.

    paired: bool, optional
        Resample all samples together (default False).

    level: float, optional
        Confidence level (default 0.95).

    n_boot: int, optional
        Number of resamples (default 2000). Unused with `draws`.

    interval: str, optional
        `"bca"` (default), `"percentile"` or `"basic"` (see `bootstrap_interval`).

    seed: int | np.random.Generator, optional
        For reproducible intervals.

    draws: array-like, optional
        Pre-computed draws of the statistic (e.g. resampled upstream) to read the interval from instead
        of resampling `samples`.

    acceleration: float, optional
        BCa only. Defaults to the jackknife acceleration of `samples`, or to 0 (the "BC" interval) when
        `draws` are given, since those need not come from resampling `samples`.

    Returns
    -------
    (low, high): tuple[float, float]
        `(nan, nan)` if the statistic is NaN on the original samples.
    """
    _check_level(level)
    _check_interval(interval)
    samples = _check_samples(samples, paired)
    estimate = float(statistic(*samples))
    if not np.isfinite(estimate):
        return float("nan"), float("nan")
    if draws is None:
        draws = bootstrap_draws(statistic, *samples, paired=paired, n_boot=n_boot, seed=seed)
        if interval == "bca" and acceleration is None:
            acceleration = jackknife_acceleration(*jackknife_values(statistic, *samples, paired=paired))
    return bootstrap_interval(draws, estimate, level, interval, acceleration or 0.0)
