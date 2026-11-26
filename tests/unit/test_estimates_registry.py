import numpy as np
import pytest

from synaptome import engine
from synaptome.estimates import ESTIMATORS, Estimator, get

RNG = np.random.default_rng(0)
X = RNG.normal(1.0, 1.0, 12)
Y = RNG.normal(0.0, 1.0, 12)
BX = (RNG.random(30) < 0.6).astype(float)
BY = (RNG.random(30) < 0.4).astype(float)
Z = RNG.normal(0.5, 1.0, 12)

ENGINE = {
    ("mean", "any"): lambda: np.mean(X),
    ("median", "any"): lambda: np.median(X),
    ("proportion", "any"): lambda: BX.mean(),
    ("mean_diff", "paired"): lambda: engine.mean_diff(X, Y, paired=True),
    ("mean_diff", "independent"): lambda: engine.mean_diff(X, Y),
    ("hodges_lehmann", "paired"): lambda: engine.hodges_lehmann(X, Y, paired=True),
    ("hodges_lehmann", "independent"): lambda: engine.hodges_lehmann(X, Y),
    ("prop_diff", "paired"): lambda: engine.prop_diff(BX, BY),
    ("odds_ratio", "paired"): lambda: engine.odds_ratio(BX, BY),
    ("cohens_d", "independent"): lambda: engine.cohens_d(X, Y),
    ("hedges_g", "independent"): lambda: engine.hedges_g(X, Y),
    ("cohens_dz", "paired"): lambda: engine.cohens_dz(X, Y),
    ("hedges_gz", "paired"): lambda: engine.hedges_gz(X, Y),
    ("rank_biserial", "paired"): lambda: engine.rank_biserial(X, Y, paired=True),
    ("rank_biserial", "independent"): lambda: engine.rank_biserial(X, Y),
    ("cles", "independent"): lambda: engine.cles(X, Y),
    ("eta_squared", "independent"): lambda: engine.eta_squared([X, Y, Z]),
    ("epsilon_squared", "independent"): lambda: engine.epsilon_squared([X, Y, Z]),
    ("partial_eta_squared", "paired"): lambda: engine.partial_eta_squared_rm(np.column_stack([X, Y, Z])),
    ("kendalls_w", "paired"): lambda: engine.kendalls_w(np.column_stack([X, Y, Z])),
}


def test_every_function_is_covered():
    assert {(e.name, k) for e in ESTIMATORS.values() for k in e.functions} == set(ENGINE)


@pytest.mark.parametrize(("name", "design"), sorted(ENGINE))
def test_point_estimate_equals_the_engine(name, design):
    est = get(name)
    binary = est.binary is True
    if est.family == "omnibus":
        assert est.functions[design](X, Y, Z) == pytest.approx(ENGINE[(name, design)]())
        return
    args = (
        (BX,)
        if est.family == "group" and binary
        else (X,)
        if est.family == "group"
        else (BX, BY)
        if binary
        else (X, Y)
    )
    assert est.functions[design](*args) == pytest.approx(ENGINE[(name, design)]())


def test_analytic_intervals_are_the_engine_ones():
    assert get("mean").intervals["any"] is engine.t_interval
    assert get("median").intervals["any"] is engine.binomial_median_interval
    assert get("proportion").intervals["any"] is engine.wilson_interval
    assert get("mean_diff").intervals["independent"] is engine.welch_interval
    assert get("hodges_lehmann").intervals["independent"] is engine.mann_whitney_interval
    assert get("mean_diff").intervals["paired"](X, Y, level=0.9) == engine.t_interval(X - Y, level=0.9)
    assert get("hodges_lehmann").intervals["paired"](X, Y) == engine.signed_rank_interval(X - Y)
    assert {e.name for e in ESTIMATORS.values() if not e.intervals} == {
        "cohens_d",
        "hedges_g",
        "cohens_dz",
        "hedges_gz",
        "rank_biserial",
        "cles",
        "eta_squared",
        "epsilon_squared",
        "partial_eta_squared",
        "kendalls_w",
    }


def test_families_flips_and_requirements():
    assert {e.name for e in ESTIMATORS.values() if e.family == "group"} == {"mean", "median", "proportion"}
    assert get("cles").flip == "complement"
    assert get("odds_ratio").flip == "reciprocal"
    assert all(
        e.flip == "negate"
        for e in ESTIMATORS.values()
        if e.family == "pair" and e.name not in ("cles", "odds_ratio")
    )
    assert "ordinal" not in get("hodges_lehmann").scales_for("paired")  # a shift needs differences
    assert "ordinal" in get("rank_biserial").scales_for("independent")
    assert "ordinal" not in get("rank_biserial").scales_for("paired")  # it ranks the differences
    assert get("mean").scales_for("any") == ("interval", "ratio")
    assert {e.name for e in ESTIMATORS.values() if e.n_eff_interval} == {"mean", "mean_diff"}
    assert {e.name for e in ESTIMATORS.values() if e.bounded} == {
        "proportion",
        "prop_diff",
        "odds_ratio",
        "rank_biserial",
        "cles",
        "eta_squared",
        "epsilon_squared",
        "partial_eta_squared",
        "kendalls_w",
    }
    omnibus = {e.name: e for e in ESTIMATORS.values() if e.family == "omnibus"}
    assert set(omnibus) == {"eta_squared", "epsilon_squared", "partial_eta_squared", "kendalls_w"}
    assert omnibus["kendalls_w"].min_groups == 3 and omnibus["eta_squared"].min_groups == 2
    assert omnibus["kendalls_w"].designs == ("paired",) and omnibus["epsilon_squared"].designs == (
        "independent",
    )
    assert "ordinal" in omnibus["kendalls_w"].scales_for("paired")
    assert "ordinal" not in omnibus["eta_squared"].scales_for("independent")


def test_unknown_names_and_invalid_entries():
    with pytest.raises(ValueError, match=r"Unknown estimator 'avg'\. Choose from"):
        get("avg")
    with pytest.raises(ValueError, match="Unknown estimator family 'trio'"):
        Estimator("x", "trio", ("any",), ("ratio",), None, {})
    with pytest.raises(ValueError, match="Unknown flip 'mirror'"):
        Estimator("x", "pair", ("paired",), ("ratio",), None, {}, flip="mirror")
