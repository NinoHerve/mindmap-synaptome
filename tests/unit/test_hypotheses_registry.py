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


@pytest.mark.parametrize("name", sorted(ENGINE))
def test_functions_are_the_engine_tests(name):
    assert get(name).function(X, Y, alternative="greater", offset=0.2) == ENGINE[name]()


def test_mcnemar_is_the_engine_test_and_takes_no_offset():
    t = get("mcnemar")
    assert t.function(BX, BY, alternative="two-sided") == engine.paired_test(BX, BY, "mcnemar")
    assert t.binary is True and not t.offset


def test_every_test_is_listed_once():
    assert set(TESTS) == {
        "wilcoxon",
        "paired_ttest",
        "ttest_ess",
        "mcnemar",
        "mannwhitneyu",
        "ttest",
        "welch",
        "bootstrap",
    }
    assert all(t.answers == ("compare",) and t.result == "pairwise" for t in TESTS.values())


def test_default_effect_sizes_are_pair_estimators_of_the_design():
    assert get("wilcoxon").effect_sizes == ("rank_biserial", "hodges_lehmann")
    assert get("mannwhitneyu").effect_sizes == ("rank_biserial", "hodges_lehmann")
    assert get("paired_ttest").effect_sizes == ("mean_diff", "hedges_gz")
    assert get("ttest").effect_sizes == get("welch").effect_sizes == ("mean_diff", "hedges_g")
    assert get("mcnemar").effect_sizes == ("odds_ratio",)
    for t in TESTS.values():
        for name in t.effect_sizes:
            est = get_estimator(name)
            assert est.family == "pair"
            assert set(t.designs) <= set(est.designs)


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
