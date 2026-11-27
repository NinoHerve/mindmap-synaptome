import dataclasses

import numpy as np
import pytest

from synaptome import engine
from synaptome.estimates import get as get_estimator
from synaptome.hypotheses import TESTS, Test, get

RNG = np.random.default_rng(0)
X = RNG.normal(1.0, 1.0, 15)
Y = RNG.normal(0.0, 1.0, 15)
BX = (RNG.random(30) < 0.7).astype(float)
BY = (RNG.random(30) < 0.3).astype(float)

ENGINE = {
    "wilcoxon": lambda: engine.paired_test(X, Y, "wilcoxon", alternative="greater", offset=0.2),
    "paired_ttest": lambda: engine.paired_test(X, Y, "ttest", alternative="greater", offset=0.2),
    "ttest_ess": lambda: engine.paired_test(X, Y, "ttest_ess", alternative="greater", offset=0.2),
    "mannwhitneyu": lambda: engine.independent_test(X, Y, "mannwhitneyu", alternative="greater", offset=0.2),
    "ttest": lambda: engine.independent_test(X, Y, "ttest", alternative="greater", offset=0.2),
    "welch": lambda: engine.independent_test(X, Y, "welch", alternative="greater", offset=0.2),
}


def same(a, b):
    """Field-by-field equality with NaN equal to NaN (Python 3.13 dataclass `==` says nan != nan)."""
    fa, fb = dataclasses.astuple(a), dataclasses.astuple(b)
    return type(a) is type(b) and all(x == y or (x != x and y != y) for x, y in zip(fa, fb, strict=True))


@pytest.mark.parametrize("name", sorted(ENGINE))
def test_functions_are_the_engine_tests(name):
    assert get(name).function(X, Y, alternative="greater", offset=0.2) == ENGINE[name]()


def test_mcnemar_is_the_engine_test_and_takes_no_offset():
    t = get("mcnemar")
    assert t.function(BX, BY, alternative="two-sided") == engine.paired_test(BX, BY, "mcnemar")
    assert t.binary is True and not t.offset


def test_every_test_is_listed_once():
    assert {name: t.result for name, t in TESTS.items()} == {
        "wilcoxon": "pairwise",
        "paired_ttest": "pairwise",
        "ttest_ess": "pairwise",
        "mcnemar": "pairwise",
        "mannwhitneyu": "pairwise",
        "ttest": "pairwise",
        "welch": "pairwise",
        "bootstrap": "pairwise",
        "friedman": "omnibus",
        "rm_anova": "omnibus",
        "kruskal": "omnibus",
        "anova": "omnibus",
        "cluster_permutation": "cluster",
        "shapiro": "normality",
        "normaltest": "normality",
    }
    assert all(t.answers == ("compare",) for t in TESTS.values() if t.result in ("pairwise", "omnibus"))
    assert get("cluster_permutation").answers == ("compare_along",)
    assert get("shapiro").answers == ("distribution", "compare")


def test_default_effect_sizes_are_estimators_of_the_design():
    assert get("wilcoxon").effect_sizes == ("rank_biserial", "hodges_lehmann")
    assert get("mannwhitneyu").effect_sizes == ("rank_biserial", "hodges_lehmann")
    assert get("paired_ttest").effect_sizes == ("mean_diff", "hedges_gz")
    assert get("ttest").effect_sizes == get("welch").effect_sizes == ("mean_diff", "hedges_g")
    assert get("mcnemar").effect_sizes == ("odds_ratio",)
    assert get("friedman").effect_sizes == ("kendalls_w",)
    assert get("rm_anova").effect_sizes == ("partial_eta_squared",)
    assert get("kruskal").effect_sizes == ("epsilon_squared",)
    assert get("anova").effect_sizes == ("eta_squared",)
    family = {"pairwise": "pair", "omnibus": "omnibus"}
    for t in TESTS.values():
        if t.result not in family:
            assert t.effect_sizes == ()
        for name in t.effect_sizes:
            est = get_estimator(name)
            assert est.family == family[t.result]
            assert set(t.designs) <= set(est.designs)


def test_omnibus_cluster_and_normality_functions_are_the_engine():
    wide = np.column_stack([X, Y, X + 0.5])
    assert get("friedman").function(wide) == engine.omnibus_paired(wide, "friedman")
    assert get("rm_anova").function(wide) == engine.omnibus_paired(wide, "rm_anova")
    assert get("kruskal").function([X, Y]) == engine.omnibus_independent([X, Y], "kruskal")
    assert get("anova").function([X, Y]) == engine.omnibus_independent([X, Y], "anova")
    assert same(get("shapiro").function(X), engine.normality(X, "shapiro"))
    big = RNG.normal(0.0, 1.0, 40)  # normaltest warns below 20 values
    assert same(get("normaltest").function(big), engine.normality(big, "normaltest"))
    assert get("cluster_permutation").function is engine.cluster_permutation
    assert get("friedman").min_groups == 3 and get("rm_anova").min_groups == 2
    assert get("shapiro").correction == "none" and get("cluster_permutation").correction == "holm"
    assert get("cluster_permutation").params == {"n_permutations": 1000, "cluster_alpha": 0.05, "seed": 0}


def test_requirements():
    assert get("wilcoxon").scales == ("interval", "ratio")  # it ranks the differences
    assert "ordinal" in get("mannwhitneyu").scales
    assert get("wilcoxon").designs == ("paired",)
    assert get("welch").designs == ("independent",)
    assert get("bootstrap").designs == ("paired", "independent")
    assert get("bootstrap").scales is None and get("bootstrap").function is None
    assert get("bootstrap").params["estimator"] == "mean_diff"
    assert get("wilcoxon").params == {"zero_method": "wilcox"}
    assert {t.name for t in TESTS.values() if t.ordered_unit == "only"} == {"ttest_ess"}


def test_unknown_names_and_invalid_entries():
    with pytest.raises(ValueError, match=r"Unknown test 'sign'\. Choose from"):
        get("sign")
    with pytest.raises(ValueError, match="Unknown ordered_unit 'maybe'"):
        Test("x", ("compare",), ("paired",), ("ratio",), False, None, ordered_unit="maybe")
    with pytest.raises(ValueError, match="Unknown result 'table'"):
        Test("x", ("compare",), ("paired",), ("ratio",), False, None, result="table")
