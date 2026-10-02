"""
Bootstrap confidence intervals for any statistic (typically an effect size).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

__all__ = ["bootstrap_ci"]

BOOTSTRAP_METHODS = ("bca", "percentile")


def bootstrap_ci(
    statistic: Callable[..., float],
    *samples: ArrayLike,
    paired: bool = False,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    method: str = "bca",
    seed: int | np.random.Generator | None = None,
) -> tuple[float, float]:
    """
    Bootstrap confidence interval of `statistic(*samples)`.

    Example: `bootstrap_ci(hedges_g, a, b)` or
    `bootstrap_ci(cohens_dz, x, y, paired=True)`.

    !!! note "Technical details"
        With `paired=True` every sample is resampled with the *same* indices,
        so pairs stay together (all samples must then have the same length).
        Otherwise each sample is resampled independently. `"bca"` is the
        bias-corrected and accelerated interval (Efron, 1987), with the
        acceleration estimated by jackknife -- one jackknife per sample for
        independent samples, combined as in Efron & Tibshirani (1993, ch. 14).
        It is more accurate than `"percentile"` for skewed statistics such as
        most effect sizes. Resamples where `statistic` returns NaN are
        ignored. NaNs in the samples are *not* dropped here -- `statistic`
        decides how to handle them (every function in `synaptome.stats`
        drops them).

    Parameters
    ----------
    statistic: callable
        Called as `statistic(*resampled_samples)`, must return a float.

    *samples: array-like
        One or more 1-D samples.

    paired: bool, optional
        Resample all samples together (default False).

    confidence: float, optional
        Confidence level (default 0.95).

    n_resamples: int, optional
        Number of bootstrap resamples (default 2000).

    method: str, optional
        `"bca"` (default) or `"percentile"`.

    seed: int | np.random.Generator, optional
        For reproducible intervals.

    Returns
    -------
    (low, high): tuple[float, float]
        `(nan, nan)` if the statistic is NaN on the original samples.
    """
    if not samples:
        raise ValueError("At least one sample is required.")
    if method not in BOOTSTRAP_METHODS:
        raise ValueError(f"Unknown method {method!r}. Choose from {list(BOOTSTRAP_METHODS)}.")
    if not 0 < confidence < 1:
        raise ValueError(f"`confidence` must be in (0, 1), got {confidence}.")

    samples = [np.asarray(s, dtype=float).ravel() for s in samples]
    if any(s.size == 0 for s in samples):
        raise ValueError("Samples must not be empty.")
    if paired and len({s.size for s in samples}) > 1:
        raise ValueError("Paired samples must all have the same length.")

    theta = float(statistic(*samples))
    if not np.isfinite(theta):
        return (float("nan"), float("nan"))

    rng = np.random.default_rng(seed)
    boot = np.empty(n_resamples)
    for i in range(n_resamples):
        if paired:
            idx = rng.integers(0, samples[0].size, samples[0].size)
            resampled = [s[idx] for s in samples]
        else:
            resampled = [s[rng.integers(0, s.size, s.size)] for s in samples]
        boot[i] = statistic(*resampled)
    boot = boot[np.isfinite(boot)]
    if boot.size == 0:
        return (float("nan"), float("nan"))

    tail = (1 - confidence) / 2
    if method == "percentile" or np.all(boot == boot[0]):
        low, high = np.quantile(boot, [tail, 1 - tail])
        return (float(low), float(high))

    # Bias correction: how far the bootstrap distribution is shifted from theta.
    prop_below = (np.sum(boot < theta) + 0.5 * np.sum(boot == theta)) / boot.size
    z0 = stats.norm.ppf(np.clip(prop_below, 1 / (boot.size + 1), boot.size / (boot.size + 1)))

    accel = _jackknife_acceleration(statistic, samples, paired)

    z = stats.norm.ppf([tail, 1 - tail])
    adjusted = stats.norm.cdf(z0 + (z0 + z) / (1 - accel * (z0 + z)))
    low, high = np.quantile(boot, adjusted)
    return (float(low), float(high))


def _jackknife_acceleration(statistic, samples, paired) -> float:
    """BCa acceleration constant from leave-one-out jackknife values."""
    if paired:
        groups = [[[np.delete(s, i) for s in samples] for i in range(samples[0].size)]]
        sizes = [samples[0].size]
    else:
        groups = []
        for j, s in enumerate(samples):
            groups.append(
                [[np.delete(t, i) if k == j else t for k, t in enumerate(samples)] for i in range(s.size)]
            )
        sizes = [s.size for s in samples]

    num, den = 0.0, 0.0
    for leave_one_out, n in zip(groups, sizes, strict=True):
        jack = np.array([statistic(*args) for args in leave_one_out], dtype=float)
        jack = jack[np.isfinite(jack)]
        if jack.size == 0:
            continue
        u = jack.mean() - jack
        num += np.sum(u**3) / n**3
        den += np.sum(u**2) / n**2
    return float(num / (6 * den**1.5)) if den > 0 else 0.0
