"""
Standalone effect sizes and estimators, usable on plain arrays.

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
    "ZERO_METHODS",
    "cles",
    "cohens_d",
    "cohens_dz",
    "epsilon_squared",
    "eta_squared",
    "hedges_g",
    "hedges_gz",
    "hodges_lehmann",
    "kendalls_w",
    "mean_diff",
    "odds_ratio",
    "partial_eta_squared_rm",
    "prop_diff",
    "rank_biserial",
]

#: How the Wilcoxon signed-rank test and the matched-pairs rank-biserial treat zero differences.
ZERO_METHODS = ("wilcox", "pratt", "zsplit")

#: Largest number of Walsh averages / pairwise differences `hodges_lehmann` materializes (~400 MB).
_MAX_PAIRWISE_TERMS = 50_000_000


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


def _check_zero_method(zero_method: str) -> None:
    if zero_method not in ZERO_METHODS:
        raise ValueError(f"Unknown zero_method {zero_method!r}. Choose from {list(ZERO_METHODS)}.")


def _check_binary(*arrays: np.ndarray) -> None:
    """Raises unless every non-NaN value is 0 or 1."""
    for v in arrays:
        v = np.asarray(v, dtype=float)
        bad = np.unique(v[~np.isnan(v) & (v != 0) & (v != 1)])
        if bad.size:
            raise ValueError(
                f"This needs a binary outcome coded 0/1, got values such as {bad[:3].tolist()}. "
                "Code the outcome as 0/1 first (averages of 0/1 values are fractions, not binary)."
            )


def _hedges_j(df: float) -> float:
    """Exact small-sample bias correction `J(df) = Gamma(df/2) / (sqrt(df/2) * Gamma((df-1)/2))`."""
    if not df > 1:
        return float("nan")
    return float(np.exp(special.gammaln(df / 2) - special.gammaln((df - 1) / 2)) / np.sqrt(df / 2))


def _walsh_averages(d: np.ndarray) -> np.ndarray:
    """Every Walsh average `(d_i + d_j) / 2`, `i <= j`, sorted."""
    n = d.size
    if n * (n + 1) // 2 > _MAX_PAIRWISE_TERMS:
        raise ValueError(
            f"Hodges-Lehmann on n={n} needs {n * (n + 1) // 2:,} Walsh averages (cap "
            f"{_MAX_PAIRWISE_TERMS:,}). Reduce the data first (e.g. average repeated observations)."
        )
    i, j = np.triu_indices(n)
    return np.sort((d[i] + d[j]) / 2)


def _pairwise_differences(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Every `a_i - b_j`, sorted."""
    if a.size * b.size > _MAX_PAIRWISE_TERMS:
        raise ValueError(
            f"Two-sample Hodges-Lehmann needs {a.size * b.size:,} pairwise differences (cap "
            f"{_MAX_PAIRWISE_TERMS:,}). Reduce the data first (e.g. average repeated observations)."
        )
    return np.sort(np.subtract.outer(a, b).ravel())


def _discordant(x: ArrayLike, y: ArrayLike) -> tuple[int, int, int]:
    """`(b, c, n)` for matched 0/1 data: pairs with x=1, y=0; with x=0, y=1; complete pairs."""
    x, y = _clean_pairs(x, y)
    _check_binary(x, y)
    return int(np.sum((x == 1) & (y == 0))), int(np.sum((x == 0) & (y == 1))), int(x.size)


def mean_diff(a: ArrayLike, b: ArrayLike, paired: bool = False) -> float:
    """
    Difference of means, `mean(a) - mean(b)`.

    With `paired=True`, `a` and `b` are matched and pairs with a NaN on either side are dropped (so this
    is the mean of the differences); otherwise NaNs are dropped from each sample separately.

    Returns `nan` if a sample is empty.
    """
    if paired:
        a, b = _clean_pairs(a, b)
    else:
        a, b = _clean(a), _clean(b)
    if a.size == 0 or b.size == 0:
        return float("nan")
    return float(a.mean() - b.mean())


def hodges_lehmann(x: ArrayLike, y: ArrayLike | None = None, paired: bool = False) -> float:
    """
    Hodges-Lehmann estimate of location (shift).

    - One sample (`y` omitted): the pseudo-median of `x`, the median of its Walsh averages
      `(x_i + x_j) / 2`, `i <= j`. The estimate that goes with the signed-rank test.
    - Paired (`paired=True`): the pseudo-median of the differences `x - y`.
    - Independent (default with `y`): the median of every difference `x_i - y_j`, the estimate that
      goes with the Mann-Whitney test.

    Memory grows with `n^2`; very large samples raise. Returns `nan` on an empty sample.
    """
    if y is None:
        d = _clean(x)
    elif paired:
        d = np.subtract(*_clean_pairs(x, y))
    else:
        a, b = _clean(x), _clean(y)
        if a.size == 0 or b.size == 0:
            return float("nan")
        return float(np.median(_pairwise_differences(a, b)))
    if d.size == 0:
        return float("nan")
    return float(np.median(_walsh_averages(d)))


def prop_diff(x: ArrayLike, y: ArrayLike) -> float:
    """
    Difference in the proportion of 1s between two matched 0/1 samples, `(b - c) / n`, where `b` counts
    the pairs with `x = 1, y = 0`, `c` those with `x = 0, y = 1` and `n` the complete pairs.

    Returns `nan` without complete pairs; raises on values other than 0, 1 and NaN.
    """
    b, c, n = _discordant(x, y)
    return float((b - c) / n) if n else float("nan")


def odds_ratio(x: ArrayLike, y: ArrayLike) -> float:
    """
    Conditional (McNemar) odds ratio of two matched 0/1 samples, `b / c`, where `b` counts the pairs with
    `x = 1, y = 0` and `c` those with `x = 0, y = 1`. 1 means no effect.

    Returns `inf` when `c = 0 < b`, and `nan` without discordant pairs.
    """
    b, c, _ = _discordant(x, y)
    if c:
        return float(b / c)
    return float("inf") if b else float("nan")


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
    return float(d * _hedges_j(a.size + b.size - 2))


def cohens_dz(x: ArrayLike, y: ArrayLike | None = None) -> float:
    """
    Cohen's dz for paired data: `mean(x - y) / sd(x - y)` (`ddof=1`). With `y`
    omitted, `x` is taken to already be the differences.
    """
    diff = _clean(x) if y is None else np.subtract(*_clean_pairs(x, y))
    if diff.size < 2:
        return float("nan")
    return _standardize(diff.mean(), diff.std(ddof=1))


def hedges_gz(x: ArrayLike, y: ArrayLike | None = None, n_eff: float | None = None) -> float:
    """
    Hedges' gz for paired data: Cohen's dz multiplied by the exact small-sample bias correction `J(df)`
    (see `hedges_g`), with `df = n - 1`, or `n_eff - 1` when an effective sample size is given (see
    `effective_sample_size`). With `y` omitted, `x` is taken to already be the differences.

    Returns `nan` with fewer than 3 pairs (or `n_eff <= 2`), where `J` is undefined.
    """
    diff = _clean(x) if y is None else np.subtract(*_clean_pairs(x, y))
    dz = cohens_dz(diff)
    if not np.isfinite(dz):
        return dz
    return float(dz * _hedges_j((diff.size if n_eff is None else n_eff) - 1))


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


def rank_biserial(a: ArrayLike, b: ArrayLike, paired: bool = False, zero_method: str = "wilcox") -> float:
    """
    Rank-biserial correlation, in [-1, 1].

    - Independent (`paired=False`): `2 * cles(a, b) - 1`, the effect size that
      goes with the Mann-Whitney U test.
    - Paired (`paired=True`): the matched-pairs version that goes with the
      Wilcoxon signed-rank test (Kerby, 2014) -- `(R+ - R-) / (sum of ranks)`,
      where `R+`/`R-` are the rank sums of the positive/negative differences
      `a - b`, ranked by absolute value.

    Parameters
    ----------
    zero_method: str, optional
        Paired only, as in the Wilcoxon test: `"wilcox"` (default) drops zero
        differences before ranking; `"pratt"` and `"zsplit"` rank them with the
        rest and keep their ranks in the denominator, so ties pull r toward 0.
    """
    _check_zero_method(zero_method)
    if not paired:
        c = cles(a, b)
        return float(2 * c - 1) if np.isfinite(c) else c

    diff = np.subtract(*_clean_pairs(a, b))
    if zero_method == "wilcox":
        diff = diff[diff != 0]
    if not np.any(diff != 0):
        return 0.0
    ranks = stats.rankdata(np.abs(diff))
    r_plus, r_minus = ranks[diff > 0].sum(), ranks[diff < 0].sum()
    return float((r_plus - r_minus) / ranks.sum())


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
