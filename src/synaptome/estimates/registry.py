"""
The estimator registry: one entry per estimator, saying what it needs of a question's design, how it is
computed (an `engine/` function) and which analytic interval goes with it (DESIGN.md 7).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from .. import engine

__all__ = ["ESTIMATORS", "FAMILIES", "FLIPS", "Estimator", "get"]

FAMILIES = ("group", "pair", "omnibus")
FLIPS = ("negate", "complement", "reciprocal")
_INTERVAL_PLUS = ("interval", "ratio")
_ORDINAL_PLUS = ("ordinal", "interval", "ratio")


@dataclass(frozen=True)
class Estimator:
    """
    One estimator.

    Attributes
    ----------
    name: str
    family: str
        `"group"` (one value per group), `"pair"` (one value per pair of groups, `a - b`) or `"omnibus"`
        (one value for all the groups together).
    designs: tuple[str, ...]
        For pair estimators: `"paired"` and / or `"independent"`. Group estimators: `("any",)`.
    scales: tuple[str, ...] | dict
        Scales of the analysed values it accepts; a dict `{design: scales}` when they differ per design
        (read them with `scales_for`).
    binary: bool | None
        True: needs a binary outcome; False: refuses one; None: either.
    functions: dict
        `{design: callable}`: group `f(x)`, paired `f(x, y)` (matched arrays), independent `f(a, b)`;
        omnibus `f(*samples)`, one sample per group (paired: matched arrays).
    intervals: dict
        `{design: callable}` analytic intervals, called like the function plus `level=` (and `n_eff=`
        when `n_eff_interval`); a design missing here has no analytic interval.
    bounded: bool
        Values live in a bounded range (proportions, probabilities, correlations, ratios): the `basic`
        bootstrap interval, which reflects draws around the estimate, is refused.
    flip: str | None
        How the value changes when the pair is read the other way round (`vs()`): `"negate"`,
        `"complement"` (1 - x) or `"reciprocal"` (1 / x).
    n_eff_interval: bool
        The analytic interval accounts for serial correlation through an effective sample size, so it
        stays valid with an ordered unit (`unit="time"`).
    min_groups: int
        Omnibus estimators: the fewest groups they need (Kendall's W: 3).
    description: str
    """

    name: str
    family: str
    designs: tuple[str, ...]
    scales: tuple[str, ...] | Mapping[str, tuple[str, ...]]
    binary: bool | None
    functions: Mapping[str, Callable[..., float]]
    intervals: Mapping[str, Callable[..., tuple[float, float]]] = field(default_factory=dict)
    bounded: bool = False
    flip: str | None = None
    n_eff_interval: bool = False
    min_groups: int = 2
    description: str = ""

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise ValueError(f"Unknown estimator family {self.family!r}. Choose from {list(FAMILIES)}.")
        if self.flip is not None and self.flip not in FLIPS:
            raise ValueError(f"Unknown flip {self.flip!r}. Choose from {list(FLIPS)}.")

    def scales_for(self, design: str) -> tuple[str, ...]:
        """The scales accepted for `design` (`"paired"`, `"independent"` or `"any"`)."""
        if isinstance(self.scales, Mapping):
            return tuple(self.scales.get(design, ()))
        return tuple(self.scales)

    def has_interval(self, design: str) -> bool:
        """Whether an analytic interval exists for `design` (`"paired"`, `"independent"` or `"any"`)."""
        return design in self.intervals


def _mean(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(x.mean()) if x.size else float("nan")


def _median(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.median(x)) if x.size else float("nan")


def _t_diff(x, y, level=0.95, n_eff=None):
    return engine.t_interval(np.subtract(x, y), level=level, n_eff=n_eff)


def _signed_rank_diff(x, y, level=0.95):
    return engine.signed_rank_interval(np.subtract(x, y), level=level)


def _paired(f: Callable) -> Callable:
    def paired(x, y):
        return f(x, y, paired=True)

    return paired


def _wide(f: Callable) -> Callable:
    """`f(wide)` of an `(n_units, k)` table, called with one matched array per group."""

    def omnibus(*samples):
        return f(np.column_stack(samples))

    return omnibus


def _samples(f: Callable) -> Callable:
    """`f(samples)` of a list of samples, called with one array per group."""

    def omnibus(*samples):
        return f(list(samples))

    return omnibus


ESTIMATORS: dict[str, Estimator] = {
    e.name: e
    for e in [
        Estimator(
            "mean",
            "group",
            ("any",),
            _INTERVAL_PLUS,
            False,
            {"any": _mean},
            {"any": engine.t_interval},
            n_eff_interval=True,
            description="Mean of each group, with a t interval.",
        ),
        Estimator(
            "median",
            "group",
            ("any",),
            _ORDINAL_PLUS,
            False,
            {"any": _median},
            {"any": engine.binomial_median_interval},
            description="Median of each group, with an exact binomial (order statistic) interval.",
        ),
        Estimator(
            "proportion",
            "group",
            ("any",),
            ("nominal", *_ORDINAL_PLUS),
            True,
            {"any": _mean},
            {"any": engine.wilson_interval},
            bounded=True,
            description="Proportion of True (1) values in each group, with a Wilson interval.",
        ),
        Estimator(
            "mean_diff",
            "pair",
            ("paired", "independent"),
            _INTERVAL_PLUS,
            None,
            {"paired": _paired(engine.mean_diff), "independent": engine.mean_diff},
            {"paired": _t_diff, "independent": engine.welch_interval},
            flip="negate",
            n_eff_interval=True,
            description="Difference of means (paired: mean of the differences); t / Welch interval.",
        ),
        Estimator(
            "hodges_lehmann",
            "pair",
            ("paired", "independent"),
            _INTERVAL_PLUS,
            False,
            {"paired": _paired(engine.hodges_lehmann), "independent": engine.hodges_lehmann},
            {"paired": _signed_rank_diff, "independent": engine.mann_whitney_interval},
            flip="negate",
            description="Hodges-Lehmann shift (goes with Wilcoxon / Mann-Whitney), with its rank interval.",
        ),
        Estimator(
            "prop_diff",
            "pair",
            ("paired",),
            ("nominal", *_ORDINAL_PLUS),
            True,
            {"paired": engine.prop_diff},
            {"paired": engine.newcombe_interval},
            bounded=True,
            flip="negate",
            description="Difference of proportions of matched binary pairs, with a Newcombe interval.",
        ),
        Estimator(
            "odds_ratio",
            "pair",
            ("paired",),
            ("nominal", *_ORDINAL_PLUS),
            True,
            {"paired": engine.odds_ratio},
            {"paired": engine.odds_ratio_interval},
            bounded=True,
            flip="reciprocal",
            description="Conditional (McNemar) odds ratio of matched binary pairs.",
        ),
        Estimator(
            "cohens_d",
            "pair",
            ("independent",),
            _INTERVAL_PLUS,
            False,
            {"independent": engine.cohens_d},
            flip="negate",
            description="Cohen's d: difference of means over the pooled SD.",
        ),
        Estimator(
            "hedges_g",
            "pair",
            ("independent",),
            _INTERVAL_PLUS,
            False,
            {"independent": engine.hedges_g},
            flip="negate",
            description="Hedges' g: Cohen's d with the small-sample correction.",
        ),
        Estimator(
            "cohens_dz",
            "pair",
            ("paired",),
            _INTERVAL_PLUS,
            False,
            {"paired": engine.cohens_dz},
            flip="negate",
            description="Cohen's dz: mean of the differences over their SD.",
        ),
        Estimator(
            "hedges_gz",
            "pair",
            ("paired",),
            _INTERVAL_PLUS,
            False,
            {"paired": engine.hedges_gz},
            flip="negate",
            description="Hedges' gz: Cohen's dz with the small-sample correction.",
        ),
        Estimator(
            "rank_biserial",
            "pair",
            ("paired", "independent"),
            # Paired, it ranks the differences, which needs meaningful differences.
            {"paired": _INTERVAL_PLUS, "independent": _ORDINAL_PLUS},
            False,
            {"paired": _paired(engine.rank_biserial), "independent": engine.rank_biserial},
            bounded=True,
            flip="negate",
            description="Rank-biserial correlation (goes with Wilcoxon / Mann-Whitney), in [-1, 1].",
        ),
        Estimator(
            "cles",
            "pair",
            ("independent",),
            _ORDINAL_PLUS,
            False,
            {"independent": engine.cles},
            bounded=True,
            flip="complement",
            description="Common-language effect size: P(a > b), ties counting half.",
        ),
        Estimator(
            "eta_squared",
            "omnibus",
            ("independent",),
            _INTERVAL_PLUS,
            False,
            {"independent": _samples(engine.eta_squared)},
            bounded=True,
            description="Eta-squared: share of the variance between groups (goes with the ANOVA).",
        ),
        Estimator(
            "epsilon_squared",
            "omnibus",
            ("independent",),
            _ORDINAL_PLUS,
            False,
            {"independent": _samples(engine.epsilon_squared)},
            bounded=True,
            description="Epsilon-squared: H / (N - 1) (goes with the Kruskal-Wallis test).",
        ),
        Estimator(
            "partial_eta_squared",
            "omnibus",
            ("paired",),
            _INTERVAL_PLUS,
            False,
            {"paired": _wide(engine.partial_eta_squared_rm)},
            bounded=True,
            description="Partial eta-squared of a repeated-measures design (goes with the RM ANOVA).",
        ),
        Estimator(
            "kendalls_w",
            "omnibus",
            ("paired",),
            _ORDINAL_PLUS,
            False,
            {"paired": _wide(engine.kendalls_w)},
            bounded=True,
            min_groups=3,
            description="Kendall's W: agreement of the units' rankings (goes with the Friedman test).",
        ),
    ]
}


def get(name: str) -> Estimator:
    """The registry entry for `name`; an unknown name lists the estimators."""
    try:
        return ESTIMATORS[name]
    except KeyError:
        raise ValueError(f"Unknown estimator {name!r}. Choose from {sorted(ESTIMATORS)}.") from None
