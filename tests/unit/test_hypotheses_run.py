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


@pytest.fixture(scope="module")
def binary():
    s = syn.Study()
    rng = np.random.default_rng(1)
    n = 40
    s.add(
        "ok",
        pd.DataFrame(
            {
                "subject": np.repeat([f"s{i:02d}" for i in range(n)], 2),
                "cond": ["u", "v"] * n,
                "ok": rng.random(2 * n) < np.tile([0.7, 0.4], n),
            }
        ),
        level="subject",
    )
    return s


@pytest.fixture(scope="module")
def ordinal():
    """An ordinal outcome, paired (`cond`) and independent (`group`)."""
    s = syn.Study()
    s.units.define("subject")
    s.variables.define("group", level="subject", dtype="category")
    s.variables.define("item", level="subject", dtype="int", dims=["cond"], scale="ordinal", range=(1, 5))
    subjects = [f"s{i}" for i in range(8)]
    s.add("group", pd.DataFrame({"subject": subjects, "group": ["a"] * 4 + ["b"] * 4}))
    frame = pd.DataFrame({"subject": np.repeat(subjects, 2), "cond": ["u", "v"] * 8})
    s.add("item", frame.assign(item=[1, 3, 2, 5, 4, 4, 2, 3, 5, 5, 3, 4, 4, 5, 5, 2]))
    return s


# -- Each test equals the engine on the question's data ------------------------------------------


@pytest.mark.parametrize(
    ("name", "engine_name", "kwargs"),
    [
        ("wilcoxon", "wilcoxon", {}),
        ("wilcoxon", "wilcoxon", {"alternative": "greater", "offset": 2.0, "zero_method": "pratt"}),
        ("paired_ttest", "ttest", {}),
        ("paired_ttest", "ttest", {"alternative": "less", "offset": 1.0}),
    ],
)
def test_paired_tests_equal_the_engine(crossover, name, engine_name, kwargs):
    q = crossover.compare("score", by="condition", reference="drug")
    pair = q.pair_data("drug", "placebo")
    r = q.test(name, **kwargs)
    expected = engine.paired_test(pair["drug"], pair["placebo"], engine_name, **kwargs)
    row = r.table.iloc[0]
    assert (row["a"], row["b"]) == ("drug", "placebo")
    assert row["statistic"] == pytest.approx(expected.statistic)
    assert row["p"] == pytest.approx(expected.p_value)
    assert row["n"] == expected.n == 24
    assert r.method["alternative"] == kwargs.get("alternative", "two-sided")
    assert r.method["offset"] == kwargs.get("offset", 0.0)
    if name == "wilcoxon":
        assert r.method["zero_method"] == kwargs.get("zero_method", "wilcox")
    else:
        assert row["df"] == expected.df


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("mannwhitneyu", {}),
        ("mannwhitneyu", {"alternative": "greater", "offset": 3.0}),
        ("ttest", {}),
        ("welch", {"alternative": "less", "offset": -2.0}),
    ],
)
def test_independent_tests_equal_the_engine(cases, name, kwargs):
    q = cases.compare("score", by="group", reference="patient")
    data = q.data
    a, b = data.loc[data["group"] == "patient", "score"], data.loc[data["group"] == "control", "score"]
    expected = engine.independent_test(a, b, name, **kwargs)
    row = q.test(name, **kwargs).table.iloc[0]
    assert row["statistic"] == pytest.approx(expected.statistic)
    assert row["p"] == pytest.approx(expected.p_value)
    assert (row["n_a"], row["n_b"]) == expected.group_sizes == (15, 15)


def test_mcnemar_equals_the_engine(binary):
    q = binary.compare("ok", by="cond")
    pair = q.pair_data("u", "v")
    expected = engine.paired_test(pair["u"].astype(float), pair["v"].astype(float), "mcnemar")
    r = q.test("mcnemar")
    row = r.table.iloc[0]
    assert (row["statistic"], row["p"]) == pytest.approx((expected.statistic, expected.p_value))
    assert "offset" not in r.method
    assert row["odds_ratio"] == pytest.approx(q.estimate("odds_ratio").table["estimate"].item())


def test_ttest_ess_on_an_ordered_unit():
    study = datasets.timepoint_pairing(n_subjects=1, n_times=300)
    q = study.compare("correlation", by="method", unit="time", reference="improved")
    r = q.test("ttest_ess")
    pair = q.pair_data("improved", "standard")
    expected = engine.paired_test(pair["improved"], pair["standard"], "ttest_ess")
    row = r.table[r.table["b"] == "standard"].iloc[0]
    assert (row["statistic"], row["p"], row["n_eff"]) == pytest.approx(
        (expected.statistic, expected.p_value, expected.n_eff)
    )
    assert row["n_eff"] < 100
    estimate = q.estimate("mean_diff").table
    assert row["mean_diff_ci_low"] == pytest.approx(
        estimate.loc[estimate["b"] == "standard", "ci_low"].item()
    )


# -- Effect sizes ------------------------------------------------------------------------------


def test_effect_sizes_equal_the_estimates(crossover):
    q = crossover.compare("score", by="condition", reference="drug")
    r = q.test("wilcoxon")
    assert r.method["effect_sizes"] == {"rank_biserial": None, "hodges_lehmann": "analytic"}
    row = r.table.iloc[0]
    hl = q.estimate("hodges_lehmann").table.iloc[0]
    assert (row["hodges_lehmann"], row["hodges_lehmann_ci_low"], row["hodges_lehmann_ci_high"]) == (
        pytest.approx((hl["estimate"], hl["ci_low"], hl["ci_high"]))
    )
    assert row["rank_biserial"] == pytest.approx(
        q.estimate("rank_biserial", ci=None).table["estimate"].item()
    )
    assert "rank_biserial_ci_low" not in r.table.columns  # no analytic interval


def test_effect_size_intervals_follow_alpha(crossover):
    q = crossover.compare("score", by="condition")
    r = q.test("paired_ttest", effect_sizes="mean_diff", alpha=0.1)
    e = q.estimate("mean_diff", confidence=0.9).table.iloc[0]
    assert r.method["confidence"] == pytest.approx(0.9)
    assert r.table["mean_diff_ci_low"].item() == pytest.approx(e["ci_low"])
    assert list(r.method["effect_sizes"]) == ["mean_diff"]


def test_effect_sizes_none_and_explicit(crossover):
    q = crossover.compare("score", by="condition")
    bare = q.test("wilcoxon", effect_sizes=())
    assert bare.method["effect_sizes"] == {}
    assert "rank_biserial" not in bare.table.columns
    chosen = q.test("wilcoxon", effect_sizes=("cohens_dz", "mean_diff"))
    assert list(chosen.method["effect_sizes"]) == ["cohens_dz", "mean_diff"]


def test_default_effect_sizes_keep_those_the_design_allows(ordinal):
    q = ordinal.compare("item", by="group", subset={"cond": "u"})
    r = q.test("mannwhitneyu")  # an ordinal outcome: no Hodges-Lehmann shift
    assert list(r.method["effect_sizes"]) == ["rank_biserial"]
    with pytest.raises(ValueError, match="hodges_lehmann needs an interval or ratio scale"):
        q.test("mannwhitneyu", effect_sizes="hodges_lehmann")


# -- Bootstrap test ----------------------------------------------------------------------------


@pytest.mark.parametrize("effect", [0.0, 1.5, 3.0, 5.0])
def test_bootstrap_p_agrees_with_its_interval(effect):
    study = datasets.crossover(n_subjects=12, effect=effect, seed=3)
    q = study.compare("score", by="condition", reference="drug")
    r = q.test("bootstrap", n_boot=400, interval="percentile")
    row = r.table.iloc[0]
    excludes = not row["mean_diff_ci_low"] <= 0.0 <= row["mean_diff_ci_high"]
    assert (row["p"] < 0.05) == excludes
    e = q.estimate("mean_diff", ci="bootstrap", n_boot=400, interval="percentile").table.iloc[0]
    assert (row["mean_diff"], row["mean_diff_ci_low"], row["mean_diff_ci_high"]) == pytest.approx(
        (e["estimate"], e["ci_low"], e["ci_high"])
    )


def test_bootstrap_p_equals_the_engine(crossover):
    q = crossover.compare("score", by="condition")
    r = q.test("bootstrap", estimator="hodges_lehmann", n_boot=300, alternative="greater", offset=1.0)
    draws = r.draws()["value"].to_numpy()
    pair = q.pair_data(*r.table.loc[0, ["a", "b"]])
    a, b = r.table.loc[0, ["a", "b"]]
    fn = lambda x, y: engine.hodges_lehmann(x, y, paired=True)  # noqa: E731
    expected_draws = engine.bootstrap_draws(fn, pair[a], pair[b], paired=True, n_boot=300, seed=0)
    np.testing.assert_allclose(draws, expected_draws)
    accel = engine.jackknife_acceleration(*engine.jackknife_values(fn, pair[a], pair[b], paired=True))
    estimate = r.table.loc[0, "hodges_lehmann"]
    p = engine.bootstrap_pvalue(draws, 1.0, "greater", "bca", estimate, accel)
    assert r.table.loc[0, "p"] == pytest.approx(p)
    assert r.method["estimator"] == "hodges_lehmann" and r.method["offset"] == 1.0
    assert {"bias", "se", "bias_se_ratio", "z0"} <= set(r.table.columns)


def test_bootstrap_defaults_to_the_estimators_null(cases):
    q = cases.compare("score", by="group")
    assert q.test("bootstrap", estimator="cles", n_boot=50, interval="percentile").method["offset"] == 0.5
    assert q.test("bootstrap", n_boot=50, seed=1, interval="percentile").method["seed"] == 1


def test_bootstrap_reads_upstream_replicates():
    study = datasets.simulation_benchmark(n_regions=6, n_runs=2, n_boot=40)
    q = study.compare("accuracy", by="method", subset={"snr": 10}, reduce={"run": "mean"}, reference="wcset")
    r = q.test("bootstrap", interval="percentile")
    assert r.method["replicates"] == "accuracy_boot"
    assert r.method["n_boot"] is None
    assert r.draws().groupby(["a", "b"]).size().tolist() == [40, 40]


# -- Corrections within a result ---------------------------------------------------------------


def test_holm_across_the_pairs_by_default(methods):
    q = methods.compare("error", by="method", subset={"sensors": "mag"}, reduce={"source": "median"})
    r = q.test("wilcoxon")
    assert len(r.table) == 3
    corrected, significant = engine.correct_pvalues(r.table["p"], "holm", 0.05)
    np.testing.assert_allclose(r.table["p_corrected"], corrected)
    assert r.table["significant"].tolist() == significant.tolist()
    assert r.method["correction"] == {"method": "holm", "alpha": 0.05, "family": "pairs", "size": 3}
    fdr = q.test("wilcoxon", correction="fdr_bh", alpha=0.01)
    np.testing.assert_allclose(fdr.table["p_corrected"], engine.correct_pvalues(r.table["p"], "fdr_bh")[0])
    assert fdr.alpha == 0.01


# -- Planted effects ---------------------------------------------------------------------------


def test_planted_effects_are_found_and_nulls_are_not(crossover, cases):
    assert crossover.compare("score", by="condition").test("wilcoxon").table["significant"].item()
    assert (
        not crossover.compare("heart_rate", by="condition").test("paired_ttest").table["significant"].item()
    )
    assert cases.compare("score", by="group").test("mannwhitneyu").table["significant"].item()
    assert not cases.compare("age", by="group").test("welch").table["significant"].item()


@pytest.mark.parametrize(("sensors", "found"), [("eeg", True), ("mag", True), ("grad", False)])
def test_planted_effects_per_sensor_type(methods, sensors, found):
    q = methods.compare(
        "error",
        by="method",
        reference="proposed",
        subset={"sensors": sensors},
        reduce={"source": "median"},
        higher_is_better=False,
    )
    r = q.test("wilcoxon", alternative="less")
    row = r.table[r.table["b"] == "baseline"].iloc[0]
    assert row["significant"] == found
    assert row["n"] == 16
    assert r.table.loc[r.table["b"] == "alternative", "n"].item() == 11  # complete cases per pair


# -- Refusals ----------------------------------------------------------------------------------


def test_design_refusals(crossover, cases):
    with pytest.raises(
        ValueError,
        match=r"mannwhitneyu is for independent comparisons, but 'condition' is a within-subject factor "
        r"\(paired\)\. Tests for this design: \['wilcoxon', 'paired_ttest', 'bootstrap'\]",
    ):
        crossover.compare("score", by="condition").test("mannwhitneyu")
    with pytest.raises(ValueError, match=r"wilcoxon is for paired comparisons.*\['mannwhitneyu', 'ttest'"):
        cases.compare("score", by="group").test("wilcoxon")
    with pytest.raises(ValueError, match="a distribution question has no pairs"):
        cases.distribution("score", by="group").test("welch")
    with pytest.raises(ValueError, match="a compare_along question compares curves"):
        datasets.longitudinal().compare_along("weight", by="group", along="week").test("welch")


def test_scale_and_binary_refusals(ordinal, binary, crossover):
    with pytest.raises(
        ValueError,
        match=r"wilcoxon needs an interval or ratio scale, but the values of 'item' are ordinal\. "
        r"No test suits them yet\.",
    ):
        ordinal.compare("item", by="cond").test("wilcoxon")
    with pytest.raises(
        ValueError, match=r"'ok' is binary: wilcoxon doesn't suit it\. Tests that do: \['mcnemar'"
    ):
        binary.compare("ok", by="cond").test("wilcoxon")
    with pytest.raises(ValueError, match=r"mcnemar needs a binary outcome.*Tests for this design"):
        crossover.compare("score", by="condition").test("mcnemar")
    with pytest.raises(ValueError, match="mcnemar tests equal proportions and takes no `offset`"):
        binary.compare("ok", by="cond").test("mcnemar", offset=0.1)


def test_ordered_unit_refusals_and_override():
    study = datasets.timepoint_pairing(n_subjects=1, n_times=200)
    q = study.compare("correlation", by="method", unit="time", reference="improved")
    with pytest.raises(
        ValueError,
        match=r"wilcoxon assumes independent observations, but the observations are positions along "
        r"'time', which are serially correlated \(effective sample size \d+\.\d of 200 positions\)\. "
        r"Use ttest_ess.*assume_independent=True",
    ):
        q.test("wilcoxon")
    with pytest.raises(ValueError, match="bootstrap assumes independent observations"):
        q.test("bootstrap")
    r = q.test("wilcoxon", assume_independent=True)
    assert r.method["assume_independent"] is True
    assert r.method["effect_sizes"] == {"rank_biserial": None, "hodges_lehmann": "analytic"}
    with pytest.raises(ValueError, match="ttest_ess already accounts for serial correlation"):
        q.test("ttest_ess", assume_independent=True)


def test_level_unit_refusals(crossover):
    q = crossover.compare("score", by="condition")
    with pytest.raises(
        ValueError, match=r"ttest_ess is for serially correlated observations.*Use paired_ttest"
    ):
        q.test("ttest_ess")
    with pytest.raises(ValueError, match="assume_independent=True only applies when the unit is an ordered"):
        q.test("wilcoxon", assume_independent=True)


@pytest.mark.parametrize(
    ("args", "kwargs", "error", "match"),
    [
        (("sign",), {}, ValueError, r"Unknown test 'sign'"),
        (("wilcoxon",), {"n_boot": 10}, TypeError, r"wilcoxon takes no parameter \['n_boot'\]"),
        (("wilcoxon",), {"alternative": "bigger"}, ValueError, "Unknown alternative 'bigger'"),
        (("wilcoxon",), {"correction": "sidak"}, ValueError, "Unknown correction 'sidak'"),
        (("wilcoxon",), {"alpha": 5}, ValueError, "`alpha` must be a number between 0 and 1"),
        (("wilcoxon",), {"offset": "1"}, TypeError, "`offset` must be a number"),
        (("wilcoxon",), {"offset": float("inf")}, ValueError, "`offset` must be finite"),
        (("wilcoxon",), {"effect_sizes": "mean"}, ValueError, r"mean is a per-group estimate.*q\.estimate"),
        (("wilcoxon",), {"effect_sizes": ("mean_diff", "mean_diff")}, ValueError, "lists a name twice"),
        (("wilcoxon",), {"effect_sizes": "cohens_d"}, ValueError, "cohens_d is for independent comparisons"),
        (("bootstrap",), {"estimator": "median"}, ValueError, "The bootstrap test needs a pair estimator"),
        (("bootstrap",), {"n_boot": 1}, ValueError, "`n_boot` must be an integer of at least 2"),
    ],
)
def test_invalid_settings(crossover, args, kwargs, error, match):
    with pytest.raises(error, match=match):
        crossover.compare("score", by="condition").test(*args, **kwargs)


def test_a_pair_that_cant_be_tested_gives_nan():
    s = syn.Study()
    s.add(
        "x",
        pd.DataFrame(
            {
                "subject": np.repeat(["a", "b", "c", "d"], 3),
                "cond": ["u", "v", "w"] * 4,
                "x": [1.0, 1.0, 2.0, 2.0, 2.0, 4.0, 3.0, 3.0, 5.0, 4.0, 4.0, 7.0],
            }
        ),
        level="subject",
    )
    r = s.compare("x", by="cond", reference="u").test("wilcoxon", effect_sizes=())
    row = r.table.set_index("b").loc["v"]  # u == v for every subject
    assert np.isnan(row["p"]) and np.isnan(row["p_corrected"]) and not row["significant"]
    assert r.method["correction"]["size"] == 1
