"""
The test registry: one entry per hypothesis test, saying which questions it answers, what it needs of
their design, the parameters it takes, the effect sizes it reports by default and the result it gives
(DESIGN.md 6).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial

from .. import engine

__all__ = ["RESULTS", "TESTS", "Test", "get"]

RESULTS = ("pairwise", "omnibus", "cluster", "normality")

_INTERVAL_PLUS = ("interval", "ratio")
_ORDINAL_PLUS = ("ordinal", "interval", "ratio")
_ANY_SCALE = ("nominal", *_ORDINAL_PLUS)


@dataclass(frozen=True)
class Test:
    """
    One hypothesis test.

    Attributes
    ----------
    name: str
    answers: tuple[str, ...]
        The question kinds it answers (`"compare"`, `"compare_along"`, `"distribution"`).
    designs: tuple[str, ...]
        `"paired"` and / or `"independent"`; `"any"` also allows a question without a factor.
    scales: tuple[str, ...] | None
        Scales of the analysed values it accepts; None: those of its estimator (`bootstrap`).
    binary: bool | None
        True: needs a binary outcome; False: refuses one; None: either.
    function: callable | None
        Pairwise: `f(x, y, alternative=, offset=, **params) -> engine.StatResult` on one pair's samples
        (paired: matched arrays); None for `bootstrap`, which reads its estimator's draws. Omnibus: `f(wide)`
        (paired, units x groups) or `f(samples)`. Cluster: `engine.cluster_permutation`. Normality:
        `f(x)`.
    params: dict
        Further parameters and their defaults (`zero_method`, `n_boot`, ...).
    effect_sizes: tuple[str, ...]
        Effect sizes reported by default, computed through `synaptome.estimates` (those the design
        doesn't allow are left out). Any pair estimator the design allows can be asked instead.
    ordered_unit: str
        `"refuse"`: assumes independent observations, refused with an ordered unit unless
        `assume_independent=True`; `"only"`: made for an ordered unit (`ttest_ess`).
    offset: bool
        Whether it takes an `offset` (a margin the difference is tested against).
    result: str
        The result it produces: `"pairwise"`, `"omnibus"`, `"cluster"` or `"normality"`.
    min_groups: int
        Omnibus tests: the fewest groups they need (Friedman: 3).
    correction: str
        Default correction of its rows (`"holm"`; `"none"` for normality, a diagnostic).
    description: str
    """

    name: str
    answers: tuple[str, ...]
    designs: tuple[str, ...]
    scales: tuple[str, ...] | None
    binary: bool | None
    function: Callable | None
    params: Mapping[str, object] = field(default_factory=dict)
    effect_sizes: tuple[str, ...] = ()
    ordered_unit: str = "refuse"
    offset: bool = True
    result: str = "pairwise"
    min_groups: int = 2
    correction: str = "holm"
    description: str = ""

    __test__ = False  # not a pytest test class

    def __post_init__(self):
        if self.ordered_unit not in ("refuse", "only"):
            raise ValueError(f"Unknown ordered_unit {self.ordered_unit!r}. Choose 'refuse' or 'only'.")
        if self.result not in RESULTS:
            raise ValueError(f"Unknown result {self.result!r}. Choose from {list(RESULTS)}.")


TESTS: dict[str, Test] = {
    t.name: t
    for t in [
        Test(
            "wilcoxon",
            ("compare",),
            ("paired",),
            _INTERVAL_PLUS,  # it ranks the differences
            False,
            partial(engine.paired_test, test="wilcoxon"),
            {"zero_method": "wilcox"},
            ("rank_biserial", "hodges_lehmann"),
            description="Wilcoxon signed-rank test of the paired differences.",
        ),
        Test(
            "paired_ttest",
            ("compare",),
            ("paired",),
            _INTERVAL_PLUS,
            False,
            partial(engine.paired_test, test="ttest"),
            effect_sizes=("mean_diff", "hedges_gz"),
            description="Paired t-test of the differences.",
        ),
        Test(
            "ttest_ess",
            ("compare",),
            ("paired",),
            _INTERVAL_PLUS,
            False,
            partial(engine.paired_test, test="ttest_ess"),
            effect_sizes=("mean_diff",),
            ordered_unit="only",
            description="Paired t-test using the effective sample size of serially correlated differences.",
        ),
        Test(
            "mcnemar",
            ("compare",),
            ("paired",),
            _ANY_SCALE,
            True,
            partial(engine.paired_test, test="mcnemar"),
            effect_sizes=("odds_ratio",),
            offset=False,
            description="Exact McNemar test of matched binary pairs (discordant pairs only).",
        ),
        Test(
            "mannwhitneyu",
            ("compare",),
            ("independent",),
            _ORDINAL_PLUS,
            False,
            partial(engine.independent_test, test="mannwhitneyu"),
            effect_sizes=("rank_biserial", "hodges_lehmann"),
            description="Mann-Whitney U test of two independent samples.",
        ),
        Test(
            "ttest",
            ("compare",),
            ("independent",),
            _INTERVAL_PLUS,
            False,
            partial(engine.independent_test, test="ttest"),
            effect_sizes=("mean_diff", "hedges_g"),
            description="Student's t-test (equal variances) of two independent samples.",
        ),
        Test(
            "welch",
            ("compare",),
            ("independent",),
            _INTERVAL_PLUS,
            False,
            partial(engine.independent_test, test="welch"),
            effect_sizes=("mean_diff", "hedges_g"),
            description="Welch's t-test (unequal variances) of two independent samples.",
        ),
        Test(
            "bootstrap",
            ("compare",),
            ("paired", "independent"),
            None,
            None,
            None,
            {
                "estimator": "mean_diff",
                "n_boot": 2000,
                "seed": 0,
                "interval": "bca",
                "replicates": None,
            },
            description=(
                "Bootstrap test of any pair estimator: the p-value and the interval come from the same "
                "draws, so they always agree."
            ),
        ),
        Test(
            "friedman",
            ("compare",),
            ("paired",),
            _ORDINAL_PLUS,
            False,
            partial(engine.omnibus_paired, test="friedman"),
            effect_sizes=("kendalls_w",),
            offset=False,
            result="omnibus",
            min_groups=3,
            description="Friedman test: do 3+ matched groups differ at all?",
        ),
        Test(
            "rm_anova",
            ("compare",),
            ("paired",),
            _INTERVAL_PLUS,
            False,
            partial(engine.omnibus_paired, test="rm_anova"),
            effect_sizes=("partial_eta_squared",),
            offset=False,
            result="omnibus",
            description="One-way repeated-measures ANOVA across matched groups.",
        ),
        Test(
            "kruskal",
            ("compare",),
            ("independent",),
            _ORDINAL_PLUS,
            False,
            partial(engine.omnibus_independent, test="kruskal"),
            effect_sizes=("epsilon_squared",),
            offset=False,
            result="omnibus",
            description="Kruskal-Wallis test: do independent groups differ at all?",
        ),
        Test(
            "anova",
            ("compare",),
            ("independent",),
            _INTERVAL_PLUS,
            False,
            partial(engine.omnibus_independent, test="anova"),
            effect_sizes=("eta_squared",),
            offset=False,
            result="omnibus",
            description="One-way ANOVA across independent groups.",
        ),
        Test(
            "cluster_permutation",
            ("compare_along",),
            ("paired", "independent"),
            _INTERVAL_PLUS,
            False,
            engine.cluster_permutation,
            {"n_permutations": 1000, "cluster_alpha": 0.05, "seed": 0},
            offset=False,
            result="cluster",
            description=(
                "Cluster permutation test of two curves along an ordered dimension (sign flips when "
                "paired, label shuffles when independent): family-wise error over the whole axis."
            ),
        ),
        Test(
            "shapiro",
            ("distribution", "compare"),
            ("paired", "independent", "any"),
            _INTERVAL_PLUS,
            False,
            partial(engine.normality, test="shapiro"),
            offset=False,
            result="normality",
            correction="none",
            description="Shapiro-Wilk normality test (paired comparisons: of each pair's differences).",
        ),
        Test(
            "normaltest",
            ("distribution", "compare"),
            ("paired", "independent", "any"),
            _INTERVAL_PLUS,
            False,
            partial(engine.normality, test="normaltest"),
            offset=False,
            result="normality",
            correction="none",
            description="D'Agostino-Pearson normality test (paired comparisons: of each pair's differences).",
        ),
    ]
}


def get(name: str) -> Test:
    """The registry entry for `name`; an unknown name lists the tests."""
    try:
        return TESTS[name]
    except KeyError:
        raise ValueError(f"Unknown test {name!r}. Choose from {sorted(TESTS)}.") from None
