"""
Hypothesis tests on plain arrays: two-sample comparisons (paired and
independent), normality, and omnibus tests across several groups.

Every function returns a `StatResult` holding the statistic, p-value, sample
sizes and, where one goes naturally with the test, an effect size. Effect
sizes follow `synaptome.engine.effect_sizes`' convention: positive means the
first sample is larger.

NaNs are dropped first (whole pairs/rows for matched data). Samples too small
for a test give NaN statistic and p-value rather than an error, so one
degenerate comparison never aborts a batch of them; empty samples raise.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

from . import effect_sizes as es
from .ess import effective_sample_size

__all__ = [
    "INDEPENDENT_TESTS",
    "NORMALITY_TESTS",
    "OMNIBUS_INDEPENDENT_TESTS",
    "OMNIBUS_PAIRED_TESTS",
    "PAIRED_TESTS",
    "StatResult",
    "independent_test",
    "normality",
    "omnibus_independent",
    "omnibus_paired",
    "paired_test",
]

PAIRED_TESTS = ("wilcoxon", "ttest", "ttest_ess", "mcnemar")
INDEPENDENT_TESTS = ("mannwhitneyu", "ttest", "welch")
NORMALITY_TESTS = ("shapiro", "normaltest")
OMNIBUS_PAIRED_TESTS = ("friedman", "rm_anova")
OMNIBUS_INDEPENDENT_TESTS = ("kruskal", "anova")
ALTERNATIVES = ("two-sided", "greater", "less")

_NAN = float("nan")


@dataclass(frozen=True)
class StatResult:
    """
    Outcome of one hypothesis test.

    Attributes
    ----------
    test: str
        Name of the test that was run.

    statistic, p_value: float
        NaN when the test couldn't be run (e.g. too few observations).

    n: int
        Observations actually used: pairs for paired tests (after dropping
        NaNs, and zero differences for Wilcoxon), subjects for repeated-
        measures omnibus tests, total observations otherwise.

    effect_size: float
        NaN for tests without a natural effect size (normality tests).

    effect_size_type: str | None
        e.g. `"cohens_dz"`, `"rank_biserial"`, `"kendalls_w"`.

    group_sizes: tuple[int, ...] | None
        Per-group sizes for independent-samples tests.

    df: float | tuple[float, float] | None
        Degrees of freedom, for t- and F-tests.

    n_eff: float | None
        Effective sample size, for `paired_test(..., test="ttest_ess")`.

    alternative: str
        `"two-sided"`, `"greater"` or `"less"`.

    offset: float
        The difference tested against: the null hypothesis is
        `first - second = offset`.

    zero_method: str | None
        How the Wilcoxon test treated zero differences; `None` for other tests.
    """

    test: str
    statistic: float
    p_value: float
    n: int
    effect_size: float = _NAN
    effect_size_type: str | None = None
    group_sizes: tuple[int, ...] | None = None
    df: float | tuple[float, float] | None = None
    n_eff: float | None = None
    alternative: str = "two-sided"
    offset: float = 0.0
    zero_method: str | None = None

    def to_dict(self) -> dict:
        """The result as a plain dict."""
        return asdict(self)


def _check_choice(value: str, choices: tuple[str, ...], name: str) -> None:
    if value not in choices:
        raise ValueError(f"Unknown {name} {value!r}. Choose from {list(choices)}.")


def _t_p_value(t: float, df: float, alternative: str) -> float:
    if alternative == "two-sided":
        return float(2 * stats.t.sf(abs(t), df))
    if alternative == "greater":
        return float(stats.t.sf(t, df))
    return float(stats.t.cdf(t, df))


# ---------------------------------------------------------------------------
# Two samples.
# ---------------------------------------------------------------------------


def paired_test(
    x: ArrayLike,
    y: ArrayLike,
    test: str = "wilcoxon",
    alternative: str = "two-sided",
    offset: float = 0.0,
    zero_method: str | None = None,
) -> StatResult:
    """
    Compares two matched samples (`x[i]` and `y[i]` come from the same unit).

    Parameters
    ----------
    x, y: array-like of shape (n,)
        Pairs with a NaN on either side are dropped.

    test: str, optional
        - `"wilcoxon"` (default): Wilcoxon signed-rank test, no normality
          assumption. Effect size: matched-pairs rank-biserial correlation,
          ranked with the same `zero_method`.
        - `"ttest"`: paired t-test. Effect size: Cohen's dz.
        - `"ttest_ess"`: paired t-test whose standard error and degrees of
          freedom use the effective sample size of the differences instead
          of `n` -- for pairs indexed by something with serial correlation
          (time points, neighbouring sensors). `x`/`y` must be in that true
          order. Effect size: Cohen's dz.
        - `"mcnemar"`: exact McNemar test for a binary outcome coded 0/1.
          Only discordant pairs carry information: `b` pairs with
          `x = 1, y = 0` and `c` with `x = 0, y = 1`; under the null
          `b ~ Binomial(b + c, 1/2)`. Statistic: `b`. p = 1 without discordant
          pairs. Effect size: difference in proportions. No `offset`.

    alternative: str, optional
        `"two-sided"` (default), `"greater"` (`x - y > offset`) or `"less"`.

    offset: float, optional
        The difference tested against (default 0): the null hypothesis is
        `x - y = offset`, so `offset=0.1, alternative="greater"` asks whether
        x beats y by more than 0.1. The test runs on `x - y - offset`; the
        effect size always describes the raw `x - y`.

    zero_method: str, optional
        Wilcoxon only: what to do with pairs whose shifted difference is
        exactly 0. `"wilcox"` (default) drops them (`n` counts the rest);
        `"pratt"` ranks them and leaves their ranks out of both sums;
        `"zsplit"` splits their ranks evenly between the sums. With
        `"pratt"`/`"zsplit"`, `n` counts every pair.

    Returns
    -------
    StatResult
    """
    _check_choice(test, PAIRED_TESTS, "paired test")
    _check_choice(alternative, ALTERNATIVES, "alternative")
    if test == "wilcoxon":
        zero_method = "wilcox" if zero_method is None else zero_method
        es._check_zero_method(zero_method)
    elif zero_method is not None:
        raise ValueError(f"`zero_method` only applies to test='wilcoxon', not {test!r}. Remove it.")
    offset = float(offset)
    if test == "mcnemar":
        if offset != 0:
            raise ValueError("McNemar tests equal proportions and takes no `offset`. Remove it.")
        es._check_binary(x, y)
    x, y = es._clean_pairs(x, y)
    if x.size == 0:
        raise ValueError("No complete pairs to compare.")
    diff = x - y
    shifted = diff - offset
    common = {"alternative": alternative, "offset": offset}

    if test == "wilcoxon":
        effect = es.rank_biserial(x, y, paired=True, zero_method=zero_method)
        nonzero = int(np.sum(shifted != 0))
        n = nonzero if zero_method == "wilcox" else int(shifted.size)
        if nonzero == 0:
            return StatResult(test, _NAN, _NAN, n, effect, "rank_biserial", zero_method=zero_method, **common)
        kept = shifted[shifted != 0] if zero_method == "wilcox" else shifted
        res = stats.wilcoxon(kept, zero_method=zero_method, alternative=alternative)
        return StatResult(
            test,
            float(res.statistic),
            float(res.pvalue),
            n,
            effect,
            "rank_biserial",
            zero_method=zero_method,
            **common,
        )

    if test == "mcnemar":
        b, c = int(np.sum(diff > 0)), int(np.sum(diff < 0))
        p = float(stats.binomtest(b, b + c, 0.5, alternative=alternative).pvalue) if b + c else 1.0
        return StatResult(test, float(b), p, int(diff.size), es.prop_diff(x, y), "prop_diff", **common)

    n = diff.size
    effect = es.cohens_dz(diff)
    n_eff = effective_sample_size(shifted) if test == "ttest_ess" else None
    n_used = n if n_eff is None else n_eff
    sd = shifted.std(ddof=1) if n > 1 else 0.0
    df = max(n_used - 1, 1.0) if n_eff is not None else n - 1

    if n < 2 or sd == 0:
        return StatResult(test, _NAN, _NAN, n, effect, "cohens_dz", df=float(df), n_eff=n_eff, **common)
    t = float(shifted.mean() / (sd / np.sqrt(n_used)))
    return StatResult(
        test,
        t,
        _t_p_value(t, df, alternative),
        n,
        effect,
        "cohens_dz",
        df=float(df),
        n_eff=n_eff,
        **common,
    )


def independent_test(
    a: ArrayLike,
    b: ArrayLike,
    test: str = "mannwhitneyu",
    alternative: str = "two-sided",
    offset: float = 0.0,
) -> StatResult:
    """
    Compares two independent samples (no correspondence between them; sizes
    may differ).

    Parameters
    ----------
    a, b: array-like
        NaNs are dropped.

    test: str, optional
        - `"mannwhitneyu"` (default): Mann-Whitney U test, no normality
          assumption. Statistic: U of `a`. Effect size: rank-biserial
          correlation.
        - `"ttest"`: Student's t-test (equal variances). Effect size: Cohen's d.
        - `"welch"`: Welch's t-test (unequal variances). Effect size: Cohen's d.

    alternative: str, optional
        `"two-sided"` (default), `"greater"` (`a` shifted above `b` by more
        than `offset`) or `"less"`.

    offset: float, optional
        The location shift tested against (default 0): the test compares
        `a - offset` with `b`. The effect size always describes the raw `a`
        vs `b`.

    Returns
    -------
    StatResult
    """
    _check_choice(test, INDEPENDENT_TESTS, "independent test")
    _check_choice(alternative, ALTERNATIVES, "alternative")
    offset = float(offset)
    a, b = es._clean(a), es._clean(b)
    if a.size == 0 or b.size == 0:
        raise ValueError("Both samples need at least one non-NaN value.")
    sizes = (int(a.size), int(b.size))
    n = sum(sizes)
    common = {"alternative": alternative, "offset": offset}
    shifted = a - offset

    if test == "mannwhitneyu":
        effect = es.rank_biserial(a, b)
        if np.all(np.concatenate([shifted, b]) == b[0]):
            return StatResult(test, _NAN, _NAN, n, effect, "rank_biserial", sizes, **common)
        res = stats.mannwhitneyu(shifted, b, alternative=alternative)
        return StatResult(
            test,
            float(res.statistic),
            float(res.pvalue),
            n,
            effect,
            "rank_biserial",
            sizes,
            **common,
        )

    effect = es.cohens_d(a, b)
    var_a = a.var(ddof=1) if a.size > 1 else _NAN
    var_b = b.var(ddof=1) if b.size > 1 else _NAN
    if test == "ttest":
        df = float(n - 2)
        se = es._pooled_sd(a, b) * np.sqrt(1 / a.size + 1 / b.size) if min(sizes) > 1 else _NAN
    else:
        se_a2, se_b2 = var_a / a.size, var_b / b.size
        se = np.sqrt(se_a2 + se_b2)
        df = (
            float((se_a2 + se_b2) ** 2 / (se_a2**2 / (a.size - 1) + se_b2**2 / (b.size - 1)))
            if se > 0
            else _NAN
        )

    if not se > 0:
        return StatResult(test, _NAN, _NAN, n, effect, "cohens_d", sizes, df=df, **common)
    t = float((shifted.mean() - b.mean()) / se)
    return StatResult(
        test,
        t,
        _t_p_value(t, df, alternative),
        n,
        effect,
        "cohens_d",
        sizes,
        df=df,
        **common,
    )


# ---------------------------------------------------------------------------
# Normality.
# ---------------------------------------------------------------------------

_NORMALITY_MIN_N = {"shapiro": 3, "normaltest": 8}


def normality(x: ArrayLike, test: str = "shapiro") -> StatResult:
    """
    Tests whether a sample could come from a normal distribution. The null
    hypothesis is normality, so a *small* p-value is evidence *against* it.

    Parameters
    ----------
    x: array-like
        NaNs are dropped.

    test: str, optional
        - `"shapiro"` (default): Shapiro-Wilk, the most powerful general
          test for small and moderate samples (needs n >= 3).
        - `"normaltest"`: D'Agostino-Pearson K^2, based on skewness and
          kurtosis (needs n >= 8, reliable from n >= 20). Less prone than
          Shapiro-Wilk to flag negligible deviations at large n.

    Returns
    -------
    StatResult
        No effect size.
    """
    _check_choice(test, NORMALITY_TESTS, "normality test")
    x = es._clean(x)
    if x.size < _NORMALITY_MIN_N[test] or np.all(x == x[0]):
        return StatResult(test, _NAN, _NAN, int(x.size))
    res = stats.shapiro(x) if test == "shapiro" else stats.normaltest(x)
    return StatResult(test, float(res.statistic), float(res.pvalue), int(x.size))


# ---------------------------------------------------------------------------
# Omnibus tests (k groups).
# ---------------------------------------------------------------------------


def omnibus_paired(wide: ArrayLike, test: str = "friedman") -> StatResult:
    """
    Tests whether k matched groups differ at all ("is there any difference
    between these methods?"). The usual next step after a significant result
    is pairwise `paired_test`s with `correct_pvalues`.

    Parameters
    ----------
    wide: array-like of shape (n_subjects, k)
        `wide[i, j]` is subject i's value in group j. Rows with any NaN are
        dropped (every subject must be observed in every group).

    test: str, optional
        - `"friedman"` (default): Friedman test, no normality assumption,
          needs k >= 3. Effect size: Kendall's W.
        - `"rm_anova"`: one-way repeated-measures ANOVA, needs k >= 2.
          Effect size: partial eta-squared. For k = 2, `F` equals the
          paired t statistic squared.

    Returns
    -------
    StatResult
    """
    _check_choice(test, OMNIBUS_PAIRED_TESTS, "paired omnibus test")
    wide = es._clean_wide(wide)
    n, k = wide.shape
    min_k = 3 if test == "friedman" else 2
    if k < min_k:
        raise ValueError(f"{test!r} needs at least {min_k} groups, got {k}.")
    if n == 0:
        raise ValueError("No subject is observed in every group.")

    if test == "friedman":
        effect = es.kendalls_w(wide)
        if n < 2 or np.all(wide == wide[:, :1]):
            return StatResult(test, _NAN, _NAN, n, effect, "kendalls_w", df=float(k - 1))
        res = stats.friedmanchisquare(*wide.T)
        return StatResult(
            test, float(res.statistic), float(res.pvalue), n, effect, "kendalls_w", df=float(k - 1)
        )

    df = (float(k - 1), float((k - 1) * (n - 1)))
    effect = es.partial_eta_squared_rm(wide)
    p = es._rm_partition(wide) if n >= 2 else None
    if p is None or p["ss_error"] <= 0:
        return StatResult(test, _NAN, _NAN, n, effect, "eta_sq_partial", df=df)
    f = (p["ss_conditions"] / df[0]) / (p["ss_error"] / df[1])
    return StatResult(test, float(f), float(stats.f.sf(f, *df)), n, effect, "eta_sq_partial", df=df)


def omnibus_independent(samples: Sequence[ArrayLike], test: str = "kruskal") -> StatResult:
    """
    Tests whether k independent groups differ at all.

    Parameters
    ----------
    samples: sequence of array-like
        One sample per group; NaNs are dropped, sizes may differ.

    test: str, optional
        - `"kruskal"` (default): Kruskal-Wallis H test, no normality
          assumption. Effect size: epsilon-squared.
        - `"anova"`: one-way ANOVA. Effect size: eta-squared.

    Returns
    -------
    StatResult
    """
    _check_choice(test, OMNIBUS_INDEPENDENT_TESTS, "independent omnibus test")
    samples = [es._clean(s) for s in samples]
    if len(samples) < 2:
        raise ValueError(f"Need at least 2 groups, got {len(samples)}.")
    if any(s.size == 0 for s in samples):
        raise ValueError("Every group needs at least one non-NaN value.")
    sizes = tuple(int(s.size) for s in samples)
    n, k = sum(sizes), len(samples)
    pooled = np.concatenate(samples)

    if test == "kruskal":
        effect = es.epsilon_squared(samples)
        if np.all(pooled == pooled[0]):
            return StatResult(test, _NAN, _NAN, n, effect, "epsilon_sq", sizes, df=float(k - 1))
        res = stats.kruskal(*samples)
        return StatResult(
            test,
            float(res.statistic),
            float(res.pvalue),
            n,
            effect,
            "epsilon_sq",
            sizes,
            df=float(k - 1),
        )

    df = (float(k - 1), float(n - k))
    effect = es.eta_squared(samples)
    ss_within = sum(np.sum((s - s.mean()) ** 2) for s in samples)
    if n <= k or ss_within == 0:
        return StatResult(test, _NAN, _NAN, n, effect, "eta_sq", sizes, df=df)
    res = stats.f_oneway(*samples)
    return StatResult(test, float(res.statistic), float(res.pvalue), n, effect, "eta_sq", sizes, df=df)
