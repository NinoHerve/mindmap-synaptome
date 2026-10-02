"""
Effective sample size of autocorrelated series.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["effective_sample_size"]


def effective_sample_size(x: ArrayLike, max_lag: int | None = None) -> float:
    """
    How many independent observations an autocorrelated series is worth:

        n_eff = n / (1 + 2 * sum_{k=1}^{K} rho_k)

    where `rho_k` is the lag-k autocorrelation of `x` (Quenouille, 1952;
    Thiebaux & Zwiers, 1984). Close to `n` for white noise, much smaller for
    strongly serially correlated data (adjacent time points, neighbouring
    sensors, ...).

    !!! note "Technical details"
        The sum stops at the first lag whose autocorrelation falls inside the
        white-noise 95% band `1.96 / sqrt(n)`, and never goes beyond
        `min(max_lag, n // 4)`, since autocorrelations at long lags are
        unreliable. `x` must be in its true temporal/spatial order -- a
        shuffled series gives a meaningless result, and this can't be
        checked. NaNs are dropped first.

    Parameters
    ----------
    x: array-like of shape (n,)
        The series, typically paired differences `a - b`, in their true order.

    max_lag: int, optional
        Largest lag to include. Defaults to `n // 4`.

    Returns
    -------
    float
        Clipped to `[1, n]`: the correction can only shrink `n`.
    """
    x = np.asarray(x, dtype=float).ravel()
    x = x[~np.isnan(x)]
    n = x.size
    if n < 2:
        return float(max(n, 1))

    centered = x - x.mean()
    denom = np.sum(centered**2)
    if denom == 0:
        return float(n)

    cap = max(1, n // 4)
    max_lag = cap if max_lag is None else min(max_lag, cap)
    band = 1.96 / np.sqrt(n)

    acf_sum = 0.0
    for k in range(1, max_lag + 1):
        rho_k = np.sum(centered[:-k] * centered[k:]) / denom
        if abs(rho_k) < band:
            break
        acf_sum += rho_k

    return float(np.clip(n / (1 + 2 * acf_sum), 1.0, n))
