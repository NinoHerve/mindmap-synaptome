"""
Standalone effect sizes, usable on plain arrays.

Sign convention: every two-sample effect size here is oriented so that
**positive means the first argument is larger** (`a > b`, or `x > y` for
paired data), so effect sizes from different tests can be read the same way.

NaNs are dropped before computing (pairwise for paired data). A zero spread
gives `0.0` when there is no difference at all and `nan` otherwise, since a
standardized difference is undefined there.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy import special, stats

__all__ = [
    "cles",
    "cohens_d",
    "cohens_dz",
    "epsilon_squared",
    "eta_squared",
    "hedges_g",
    "kendalls_w",
    "partial_eta_squared_rm",
    "rank_biserial",
]


def _clean(a: ArrayLike) -> np.ndarray:
    a = np.asarray(a, dtype=float).ravel()
    return a[~np.isnan(a)]


def _clean_pairs(x: ArrayLike, y: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.shape != y.shape:
        raise ValueError(f"Paired samples must have the same length (got {x.shape[0]} and {y.shape[0]}).")
    keep = ~(np.isnan(x) | np.isnan(y))
    return x[keep], y[keep]


def _clean_wide(wide: ArrayLike) -> np.ndarray:
    wide = np.asarray(wide, dtype=float)
    if wide.ndim != 2:
        raise ValueError(f"`wide` must be 2-D (n_subjects, n_groups), got shape {wide.shape}.")
    return wide[~np.isnan(wide).any(axis=1)]


def _standardize(mean_diff: float, sd: float) -> float:
    if sd > 0:
        return float(mean_diff / sd)
    return 0.0 if mean_diff == 0 else float("nan")


def _pooled_sd(a: np.ndarray, b: np.ndarray) -> float:
    n_a, n_b = a.size, b.size
    return float(np.sqrt(((n_a - 1) * a.var(ddof=1) + (n_b - 1) * b.var(ddof=1)) / (n_a + n_b - 2)))


def cohens_d(a: ArrayLike, b: ArrayLike) -> float:
    """
    Cohen's d for two independent samples: `(mean(a) - mean(b)) / pooled_sd`,
    with the pooled standard deviation using `ddof=1` in each sample.

    Returns `nan` if either sample has fewer than 2 values.
    """
    a, b = _clean(a), _clean(b)
    if a.size < 2 or b.size < 2:
        return float("nan")
    return _standardize(a.mean() - b.mean(), _pooled_sd(a, b))


def hedges_g(a: ArrayLike, b: ArrayLike) -> float:
    """
    Hedges' g: Cohen's d multiplied by the exact small-sample bias correction
    `J(df) = Gamma(df/2) / (sqrt(df/2) * Gamma((df-1)/2))`, `df = n_a + n_b - 2`.
    """
    a, b = _clean(a), _clean(b)
    d = cohens_d(a, b)
    if not np.isfinite(d):
        return d
    df = a.size + b.size - 2
    j = np.exp(special.gammaln(df / 2) - special.gammaln((df - 1) / 2)) / np.sqrt(df / 2)
    return float(d * j)


def cohens_dz(x: ArrayLike, y: ArrayLike | None = None) -> float:
    """
    Cohen's dz for paired data: `mean(x - y) / sd(x - y)` (`ddof=1`). With `y`
    omitted, `x` is taken to already be the differences.
    """
    diff = _clean(x) if y is None else np.subtract(*_clean_pairs(x, y))
    if diff.size < 2:
        return float("nan")
    return _standardize(diff.mean(), diff.std(ddof=1))


def cles(a: ArrayLike, b: ArrayLike) -> float:
    """
    Common-language effect size: the probability that a random value of `a`
    exceeds a random value of `b`, ties counting half. 0.5 means no effect.
    """
    a, b = _clean(a), _clean(b)
    if a.size == 0 or b.size == 0:
        return float("nan")
    ranks = stats.rankdata(np.concatenate([a, b]))
    u_a = ranks[: a.size].sum() - a.size * (a.size + 1) / 2
    return float(u_a / (a.size * b.size))


def rank_biserial(a: ArrayLike, b: ArrayLike, paired: bool = False) -> float:
    """
    Rank-biserial correlation, in [-1, 1].

    - Independent (`paired=False`): `2 * cles(a, b) - 1`, the effect size that
      goes with the Mann-Whitney U test.
    - Paired (`paired=True`): the matched-pairs version that goes with the
      Wilcoxon signed-rank test (Kerby, 2014) -- `(R+ - R-) / (R+ + R-)`, where
      `R+`/`R-` are the rank sums of the positive/negative differences
      `a - b`, ranked by absolute value. Zero differences are dropped.
    """
    if not paired:
        c = cles(a, b)
        return float(2 * c - 1) if np.isfinite(c) else c

    diff = np.subtract(*_clean_pairs(a, b))
    diff = diff[diff != 0]
    if diff.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(diff))
    r_plus, r_minus = ranks[diff > 0].sum(), ranks[diff < 0].sum()
    return float((r_plus - r_minus) / (r_plus + r_minus))


def _rm_partition(wide: np.ndarray) -> dict[str, float]:
    """Sum-of-squares partition of a one-way repeated-measures design (rows = subjects, cols = groups)."""
    n, k = wide.shape
    grand = wide.mean()
    ss_conditions = n * np.sum((wide.mean(axis=0) - grand) ** 2)
    ss_subjects = k * np.sum((wide.mean(axis=1) - grand) ** 2)
    ss_total = np.sum((wide - grand) ** 2)
    return {
        "ss_conditions": float(ss_conditions),
        "ss_subjects": float(ss_subjects),
        "ss_error": float(max(ss_total - ss_conditions - ss_subjects, 0.0)),
    }


def partial_eta_squared_rm(wide: ArrayLike) -> float:
    """
    Partial eta-squared of a one-way repeated-measures design:
    `SS_conditions / (SS_conditions + SS_error)`.

    `wide` has shape `(n_subjects, n_groups)`; rows with any NaN are dropped.
    """
    wide = _clean_wide(wide)
    if wide.shape[0] < 2 or wide.shape[1] < 2:
        return float("nan")
    p = _rm_partition(wide)
    denom = p["ss_conditions"] + p["ss_error"]
    return float(p["ss_conditions"] / denom) if denom > 0 else 0.0


def kendalls_w(wide: ArrayLike) -> float:
    """
    Kendall's coefficient of concordance W, the effect size that goes with the
    Friedman test: `chi2_friedman / (n * (k - 1))`, in [0, 1].

    `wide` has shape `(n_subjects, n_groups)`; rows with any NaN are dropped.
    Uses the tie-corrected Friedman statistic.
    """
    wide = _clean_wide(wide)
    n, k = wide.shape
    if n < 2 or k < 3:
        return float("nan")
    if np.all(wide == wide[:, :1]):
        return 0.0  # every subject ties all groups: no concordance to measure
    chi2 = stats.friedmanchisquare(*wide.T).statistic
    return float(chi2 / (n * (k - 1)))


def eta_squared(samples: Sequence[ArrayLike]) -> float:
    """Eta-squared of a one-way independent design: `SS_between / SS_total`."""
    samples = [_clean(s) for s in samples]
    pooled = np.concatenate(samples)
    if pooled.size < 2:
        return float("nan")
    grand = pooled.mean()
    ss_between = sum(s.size * (s.mean() - grand) ** 2 for s in samples if s.size)
    ss_total = np.sum((pooled - grand) ** 2)
    return float(ss_between / ss_total) if ss_total > 0 else 0.0


def epsilon_squared(samples: Sequence[ArrayLike]) -> float:
    """
    Epsilon-squared, the rank-based effect size that goes with the
    Kruskal-Wallis test: `H / (N - 1)`, in [0, 1] (Tomczak & Tomczak, 2014).
    """
    samples = [_clean(s) for s in samples]
    n_total = sum(s.size for s in samples)
    if n_total < 2 or sum(s.size > 0 for s in samples) < 2:
        return float("nan")
    pooled = np.concatenate(samples)
    if np.all(pooled == pooled[0]):
        return 0.0
    h = stats.kruskal(*[s for s in samples if s.size]).statistic
    return float(h / (n_total - 1))
