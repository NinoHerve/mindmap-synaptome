import numpy as np
import pandas as pd
import pytest

import synaptome as syn
from synaptome import datasets, engine

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")


@pytest.fixture(scope="module")
def crossover():
    return datasets.crossover(n_subjects=24)


@pytest.fixture(scope="module")
def cases():
    return datasets.case_control(n_per_group=15)


@pytest.fixture(scope="module")
def methods():
    return datasets.method_comparison()


# -- Estimates equal the engine on the question's data ----------------------------------------

PAIRED = ["mean_diff", "hodges_lehmann", "cohens_dz", "hedges_gz", "rank_biserial"]
INDEPENDENT = ["mean_diff", "hodges_lehmann", "cohens_d", "hedges_g", "rank_biserial", "cles"]


@pytest.mark.parametrize("name", PAIRED)
def test_paired_estimates_equal_the_engine(crossover, name):
    q = crossover.compare("score", by="condition", reference="drug")
    pair = q.pair_data("drug", "placebo")
    e = q.estimate(name, ci=None)
    fn = getattr(engine, name)
    expected = (
        fn(pair["drug"], pair["placebo"], paired=True)
        if name in ("mean_diff", "hodges_lehmann", "rank_biserial")
        else fn(pair["drug"], pair["placebo"])
    )
    assert e.table["estimate"].item() == pytest.approx(expected)
    assert e.table["n"].item() == 24
    assert "ci_low" not in e.table.columns


@pytest.mark.parametrize("name", INDEPENDENT)
def test_independent_estimates_equal_the_engine(cases, name):
    q = cases.compare("score", by="group", reference="patient")
    data = q.data
    a, b = data.loc[data["group"] == "patient", "score"], data.loc[data["group"] == "control", "score"]
    e = q.estimate(name, ci=None)
    assert e.table["estimate"].item() == pytest.approx(getattr(engine, name)(a, b))
    assert e.table[["n_a", "n_b"]].iloc[0].tolist() == [15, 15]


def test_analytic_intervals_equal_the_engine(crossover, cases):
    q = crossover.compare("score", by="condition", reference="drug")
    pair = q.pair_data("drug", "placebo")
    d = pair["drug"] - pair["placebo"]
    row = q.estimate("mean_diff", confidence=0.9).table.iloc[0]
    assert (row["ci_low"], row["ci_high"]) == pytest.approx(engine.t_interval(d, level=0.9))
    row = q.estimate("hodges_lehmann").table.iloc[0]
    assert (row["ci_low"], row["ci_high"]) == pytest.approx(engine.signed_rank_interval(d))
    qi = cases.compare("score", by="group", reference="patient")
    data = qi.data
    a, b = data.loc[data["group"] == "patient", "score"], data.loc[data["group"] == "control", "score"]
    row = qi.estimate("mean_diff").table.iloc[0]
    assert (row["ci_low"], row["ci_high"]) == pytest.approx(engine.welch_interval(a, b))
    row = qi.estimate("hodges_lehmann").table.iloc[0]
    assert (row["ci_low"], row["ci_high"]) == pytest.approx(engine.mann_whitney_interval(a, b))


def test_group_estimates_per_group(methods):
    q = methods.compare("error", by="method", subset={"sensors": "eeg"}, reduce={"source": "median"})
    e = q.estimate("median")
    data = q.data
    assert e.table["method"].tolist() == ["alternative", "baseline", "proposed"]
    for row in e.table.to_dict("records"):
        x = data.loc[data["method"] == row["method"], "error"]
        assert row["estimate"] == pytest.approx(np.median(x))
        assert (row["ci_low"], row["ci_high"]) == pytest.approx(engine.binomial_median_interval(x))
        assert row["n"] == len(x)
    assert e.table["n"].tolist() == [11, 16, 16]


def test_distribution_without_groups(cases):
    e = cases.distribution("score").estimate("mean")
    assert e.table.columns.tolist() == ["estimate", "ci_low", "ci_high", "n"]
    assert e.table["n"].item() == 30


def test_estimates_along_a_dimension():
    study = datasets.method_comparison(n_subjects=6, n_sources=30, n_missing=1, n_depth_bins=3)
    q = study.compare_along(
        "error_depth", by="method", along="depth_bin", subset={"sensors": "eeg"}, reference="proposed"
    )
    e = q.estimate("mean_diff")
    assert len(e.table) == 2 * 3
    pair = q.pair_data("proposed", "baseline")
    for row in e.table[e.table["b"] == "baseline"].to_dict("records"):
        part = pair[pair["depth_bin"] == row["depth_bin"]]
        assert row["estimate"] == pytest.approx((part["proposed"] - part["baseline"]).mean())


def test_ordered_unit_uses_the_effective_sample_size():
    study = datasets.timepoint_pairing(n_subjects=1, n_times=300)
    q = study.compare("correlation", by="method", unit="time", reference="improved", pairs=None)
    e = q.estimate("mean_diff")
    pair = q.pair_data("improved", "standard")
    d = (pair["improved"] - pair["standard"]).to_numpy()
    row = e.table[e.table["b"] == "standard"].iloc[0]
    n_eff = engine.effective_sample_size(d)
    assert row["n_eff"] == pytest.approx(n_eff)
    assert (row["ci_low"], row["ci_high"]) == pytest.approx(engine.t_interval(d, n_eff=n_eff))
    assert n_eff < 100  # far fewer than 300 independent samples
    group = q.estimate("mean").table
    assert "n_eff" in group.columns


# -- Bootstrap ---------------------------------------------------------------------------------


def test_bootstrap_equals_the_engine_and_is_reproducible(crossover):
    q = crossover.compare("score", by="condition", reference="drug")
    pair = q.pair_data("drug", "placebo")
    e = q.estimate("hedges_gz", ci="bootstrap", n_boot=300, seed=5)
    row = e.table.iloc[0]
    expected = engine.bootstrap_ci(
        engine.hedges_gz, pair["drug"], pair["placebo"], paired=True, n_boot=300, seed=5
    )
    assert (row["ci_low"], row["ci_high"]) == pytest.approx(expected)
    again = q.estimate("hedges_gz", ci="bootstrap", n_boot=300, seed=5).table
    pd.testing.assert_frame_equal(e.table, again)
    assert {"bias", "se", "bias_se_ratio", "z0"} <= set(e.table.columns)
    assert e.method["seed"] == 5 and e.method["n_boot"] == 300 and e.method["interval"] == "bca"


def test_bootstrap_percentile_on_independent_groups(cases):
    q = cases.compare("score", by="group", reference="patient")
    data = q.data
    a, b = data.loc[data["group"] == "patient", "score"], data.loc[data["group"] == "control", "score"]
    row = q.estimate("cles", ci="bootstrap", n_boot=200, interval="percentile").table.iloc[0]
    expected = engine.bootstrap_ci(engine.cles, a, b, n_boot=200, seed=0, interval="percentile")
    assert (row["ci_low"], row["ci_high"]) == pytest.approx(expected)


def test_upstream_replicates_are_used():
    study = datasets.simulation_benchmark(n_regions=6, n_runs=2, n_boot=50)
    q = study.compare("accuracy", by="method", subset={"snr": 10}, reduce={"run": "mean"}, reference="wcset")
    e = q.estimate("mean_diff", ci="bootstrap", interval="percentile")
    assert e.method["replicates"] == "accuracy_boot"
    assert e.method["n_boot"] is None and e.method["seed"] is None
    boot = study.to_df("accuracy_boot")
    boot = (
        boot[boot["snr"] == 10]
        .groupby(["region", "method", "draw"])["accuracy_boot"]
        .mean()
        .unstack("method")
    )
    draws = (boot["wcset"] - boot["a"]).groupby(level="draw").mean().to_numpy()
    row = e.table[e.table["b"] == "a"].iloc[0]
    expected = engine.bootstrap_interval(draws, row["estimate"], 0.95, "percentile")
    assert (row["ci_low"], row["ci_high"]) == pytest.approx(expected)
    resampled = q.estimate("mean_diff", ci="bootstrap", interval="percentile", replicates=False, n_boot=100)
    assert resampled.method["replicates"] is None
    assert resampled.table["ci_low"].iloc[0] != row["ci_low"]
    named = q.estimate("mean", ci="bootstrap", interval="percentile", replicates="accuracy_boot")
    assert named.method["replicates"] == "accuracy_boot"


# -- Refusals ----------------------------------------------------------------------------------


@pytest.fixture
def likert():
    s = syn.Study()
    s.units.define("subject")
    s.variables.define("item", level="subject", dtype="int", dims=["cond"], scale="ordinal", range=(1, 5))
    s.variables.define(
        "mood",
        level="subject",
        dtype="category",
        dims=["cond"],
        scale="ordinal",
        categories=("low", "mid", "high"),
    )
    frame = pd.DataFrame({"subject": ["a", "a", "b", "b", "c", "c"], "cond": ["u", "v"] * 3})
    s.add("item", frame.assign(item=[1, 3, 2, 5, 4, 4]))
    s.add("mood", frame.assign(mood=["low", "mid", "mid", "high", "low", "low"]))
    return s


def test_scale_refusals_name_what_fits(likert):
    q = likert.compare("item", by="cond")
    with pytest.raises(
        ValueError,
        match=r"mean_diff needs an interval or ratio scale, but the values of 'item' are ordinal\. "
        r"No estimator suits them yet\. Per-group estimators that suit them: \['median'\]",
    ):
        q.estimate("mean_diff")
    with pytest.raises(ValueError, match=r"hodges_lehmann needs an interval or ratio scale"):
        q.estimate("hodges_lehmann")
    with pytest.raises(ValueError, match=r"rank_biserial needs an interval or ratio scale"):
        q.estimate("rank_biserial", ci=None)  # paired, it ranks the differences
    assert q.estimate("median").table["estimate"].tolist() == [2.0, 4.0]
    with pytest.raises(ValueError, match=r"needs numeric values.*stored as labels are not supported yet"):
        likert.compare("mood", by="cond").estimate("median")


def test_assumed_scale_is_pointed_out():
    s = syn.Study()
    s.units.define("subject")
    s.variables.define("x", level="subject", dtype="category", dims=["g"])  # no scale declared
    s.add("x", pd.DataFrame({"subject": ["a", "b"], "g": ["u", "v"], "x": ["p", "q"]}))
    with pytest.raises(
        ValueError, match=r"are nominal \(assumed: declare it with study.variables.update\('x', scale=...\)\)"
    ):
        s.compare("x", by="g").estimate("median")


def test_binary_refusals():
    crossed = datasets.crossed(n_subjects=4, n_stimuli=4, n_repeats=1)
    s = syn.Study()
    s.add(
        "ok",
        pd.DataFrame(
            {
                "subject": [f"s{i}" for i in range(6) for _ in (0, 1)],
                "cond": ["u", "v"] * 6,
                "ok": [True, False, True, True, False, False, True, False, False, True, True, False],
            }
        ),
        level="subject",
    )
    q = s.compare("ok", by="cond")
    with pytest.raises(
        ValueError, match=r"'ok' is binary: mean_diff doesn't suit it\. Use prop_diff or odds_ratio"
    ):
        q.estimate("mean_diff")
    with pytest.raises(ValueError, match=r"'ok' is binary: mean doesn't suit it\. Use proportion"):
        q.estimate("mean")
    assert q.estimate("proportion").table["estimate"].tolist() == [4 / 6, 2 / 6]
    assert q.estimate("prop_diff").table["estimate"].item() == pytest.approx(engine.prop_diff(*_pair(q)))
    reduced = crossed.compare("correct", by="condition", reduce={"trial": "mean"}, unit="subject")
    with pytest.raises(ValueError, match=r"proportion needs a binary outcome.*turned it into proportions"):
        reduced.estimate("proportion")


def _pair(q):
    pair = q.pair_data("u", "v")
    return pair["u"].astype(float), pair["v"].astype(float)


def test_design_and_kind_refusals(crossover, cases):
    paired = crossover.compare("score", by="condition")
    with pytest.raises(
        ValueError,
        match=r"cohens_d is for independent comparisons, but 'condition' is a within-subject "
        r"factor.*cohens_dz",
    ):
        paired.estimate("cohens_d", ci=None)
    with pytest.raises(
        ValueError, match=r"prop_diff is for paired comparisons, but 'group' is a between-subject factor"
    ):
        cases.compare("score", by="group").estimate("prop_diff")
    with pytest.raises(ValueError, match="a distribution question has no factor to compare"):
        cases.distribution("score", by="group").estimate("mean_diff")


def test_interval_refusals(crossover):
    q = crossover.compare("score", by="condition")
    with pytest.raises(ValueError, match=r"cohens_dz has no analytic interval: use ci='bootstrap'"):
        q.estimate("cohens_dz")
    with pytest.raises(
        ValueError, match="The basic bootstrap interval can fall outside rank_biserial's range"
    ):
        q.estimate("rank_biserial", ci="bootstrap", interval="basic")
    tp = datasets.timepoint_pairing(n_subjects=1, n_times=20)
    ordered = tp.compare("correlation", by="method", unit="time")
    with pytest.raises(
        ValueError,
        match=r"serially correlated \(effective sample size \d+\.\d of 20 positions\): resampling them "
        r"one by one.*assume_independent=True",
    ):
        ordered.estimate("mean_diff", ci="bootstrap")
    with pytest.raises(ValueError, match="hodges_lehmann's interval assumes independent observations"):
        ordered.estimate("hodges_lehmann")
    assert ordered.estimate("hodges_lehmann", ci=None).table["estimate"].notna().all()


def test_assume_independent_override():
    tp = datasets.timepoint_pairing(n_subjects=1, n_times=20)
    ordered = tp.compare("correlation", by="method", unit="time", reference="improved", pairs=None)
    e = ordered.estimate("hodges_lehmann", assume_independent=True)
    pair = ordered.pair_data("improved", "standard")
    row = e.table[e.table["b"] == "standard"].iloc[0]
    assert (row["ci_low"], row["ci_high"]) == pytest.approx(
        engine.signed_rank_interval(pair["improved"] - pair["standard"])
    )
    assert e.method["assume_independent"] is True
    boot = ordered.estimate(
        "mean_diff", ci="bootstrap", n_boot=50, interval="percentile", assume_independent=True
    )
    assert "n_eff" not in boot.table.columns  # treated as independent: no effective sample size
    assert "assume_independent" not in ordered.estimate("mean_diff").method


def test_assume_independent_needs_an_ordered_unit(crossover):
    q = crossover.compare("score", by="condition")
    with pytest.raises(ValueError, match="assume_independent=True only applies when the unit is an ordered"):
        q.estimate("mean_diff", assume_independent=True)
    with pytest.raises(TypeError, match="`assume_independent` must be True or False"):
        q.estimate("mean_diff", assume_independent="yes")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"ci": "exact"}, r"Unknown ci='exact'"),
        ({"confidence": 95}, "`confidence` must be a number between 0 and 1"),
        ({"confidence": 0.0}, "`confidence` must be a number between 0 and 1"),
        ({"ci": "bootstrap", "n_boot": 1}, "`n_boot` must be an integer of at least 2"),
        ({"ci": "bootstrap", "interval": "studentized"}, "Unknown interval 'studentized'"),
        ({"replicates": "accuracy_boot"}, "`replicates=` only applies with ci='bootstrap'"),
        ({"ci": "bootstrap", "replicates": "nope"}, r"'nope' isn't a replicate variable of 'score'"),
        ({"ci": "bootstrap", "replicates": 3}, "`replicates` must be a variable name"),
    ],
)
def test_invalid_settings(crossover, kwargs, match):
    with pytest.raises((ValueError, TypeError), match=match):
        crossover.compare("score", by="condition").estimate("mean_diff", **kwargs)


def test_unknown_estimator(crossover):
    with pytest.raises(ValueError, match="Unknown estimator 'avg'"):
        crossover.compare("score", by="condition").estimate("avg")


# -- Planted effects ---------------------------------------------------------------------------


def test_planted_effects_are_inside_the_intervals_and_nulls_cover_zero(crossover):
    effect = crossover.compare("score", by="condition", reference="drug").estimate("mean_diff").table.iloc[0]
    assert effect["ci_low"] < 5.0 < effect["ci_high"] and effect["ci_low"] > 0
    null = (
        crossover.compare("heart_rate", by="condition", reference="drug").estimate("mean_diff").table.iloc[0]
    )
    assert null["ci_low"] < 0 < null["ci_high"]


def test_planted_effects_in_the_method_comparison(methods):
    for sensor, planted in {"eeg": -0.05, "mag": -0.05, "grad": 0.0}.items():
        q = methods.compare(
            "error",
            by="method",
            pairs=[("proposed", "baseline")],
            subset={"sensors": sensor},
            reduce={"source": "median"},
        )
        row = q.estimate("hodges_lehmann").table.iloc[0]
        assert row["ci_low"] < planted < row["ci_high"]
        assert bool(row["ci_high"] < 0) is (planted < 0)


@pytest.mark.slow
def test_mean_diff_interval_coverage():
    hits = 0
    for seed in range(200):
        study = datasets.crossover(n_subjects=12, effect=5.0, seed=seed)
        row = study.compare("score", by="condition", reference="drug").estimate("mean_diff").table.iloc[0]
        hits += row["ci_low"] < 5.0 < row["ci_high"]
    assert 0.9 <= hits / 200 <= 0.99


# -- Omnibus estimators ------------------------------------------------------------------------


def _wide(q):
    data = q.data
    wide = data.pivot(index="subject", columns=q.design.by, values=q.design.outcome)
    return wide[list(q.design.groups)].dropna()


def test_omnibus_estimates_equal_the_engine(methods):
    q = methods.compare("error", by="method", subset={"sensors": "eeg"}, reduce={"source": "median"})
    wide = _wide(q)
    w = q.estimate("kendalls_w", ci=None).table
    assert w["estimate"].item() == pytest.approx(engine.kendalls_w(wide.to_numpy()))
    assert (w["n"].item(), w["k"].item()) == (11, 3)  # subjects observed with every method
    eta = q.estimate("partial_eta_squared", ci=None).table["estimate"].item()
    assert eta == pytest.approx(engine.partial_eta_squared_rm(wide.to_numpy()))


def test_independent_omnibus_estimates(cases):
    q = cases.compare("score", by="group")
    data = q.data
    samples = [data.loc[data["group"] == g, "score"].to_numpy() for g in q.design.groups]
    assert q.estimate("eta_squared", ci=None).table["estimate"].item() == pytest.approx(
        engine.eta_squared(samples)
    )
    e = q.estimate("epsilon_squared", ci=None).table
    assert e["estimate"].item() == pytest.approx(engine.epsilon_squared(samples))
    assert (e["n"].item(), e["k"].item()) == (30, 2)


def test_omnibus_bootstrap_is_reproducible(methods):
    q = methods.compare("error", by="method", subset={"sensors": "mag"}, reduce={"source": "median"})
    a = q.estimate("partial_eta_squared", ci="bootstrap", n_boot=100, interval="percentile").table
    b = q.estimate("partial_eta_squared", ci="bootstrap", n_boot=100, interval="percentile").table
    pd.testing.assert_frame_equal(a, b)
    assert a["ci_low"].item() <= a["estimate"].item() <= a["ci_high"].item() <= 1


def test_omnibus_refusals(crossover, cases, methods):
    with pytest.raises(ValueError, match=r"kendalls_w needs at least 3 groups, but 'condition' has 2"):
        crossover.compare("score", by="condition").estimate("kendalls_w", ci=None)
    with pytest.raises(
        ValueError,
        match=r"eta_squared is for independent comparisons.*\['partial_eta_squared', 'kendalls_w'\]",
    ):
        methods.compare(
            "error", by="method", subset={"sensors": "eeg"}, reduce={"source": "median"}
        ).estimate("eta_squared", ci=None)
    with pytest.raises(ValueError, match="eta_squared has no analytic interval"):
        cases.compare("score", by="group").estimate("eta_squared")
    with pytest.raises(ValueError, match="compares groups, but a distribution question has no factor"):
        cases.distribution("score").estimate("eta_squared", ci=None)
    with pytest.raises(ValueError, match="vs\\(\\) compares pairs; eta_squared is an omnibus estimate"):
        cases.compare("score", by="group").estimate("eta_squared", ci=None).vs()
    bench = datasets.simulation_benchmark(n_regions=4, n_runs=2, n_boot=5)
    q = bench.compare("accuracy", by="method", subset={"snr": 10}, reduce={"run": "mean"})
    with pytest.raises(ValueError, match="Upstream replicates aren't supported for omnibus estimators"):
        q.estimate("partial_eta_squared", ci="bootstrap", replicates="accuracy_boot")
    auto = q.estimate("partial_eta_squared", ci="bootstrap", n_boot=20, interval="percentile")
    assert auto.method["replicates"] is None  # resampled, not the upstream draws
