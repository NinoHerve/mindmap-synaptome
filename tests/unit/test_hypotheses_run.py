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
    with pytest.raises(ValueError, match="a distribution question has no factor to compare"):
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


# -- Omnibus tests -----------------------------------------------------------------------------


def _eeg(methods, **kwargs):
    return methods.compare(
        "error", by="method", subset={"sensors": "eeg"}, reduce={"source": "median"}, **kwargs
    )


@pytest.mark.parametrize("name", ["friedman", "rm_anova"])
def test_paired_omnibus_equals_the_engine(methods, name):
    q = _eeg(methods)
    wide = q.data.pivot(index="subject", columns="method", values="error")[list(q.design.groups)].dropna()
    expected = engine.omnibus_paired(wide.to_numpy(), name)
    r = q.test(name)
    row = r.table.iloc[0]
    assert (row["statistic"], row["p"]) == pytest.approx((expected.statistic, expected.p_value))
    assert (row["n"], row["k"]) == (11, 3)
    if name == "rm_anova":
        assert (row["df1"], row["df2"]) == expected.df
        assert row["partial_eta_squared"] == pytest.approx(expected.effect_size)
    else:
        assert row["df"] == expected.df and row["kendalls_w"] == pytest.approx(expected.effect_size)
    assert r.method["correction"]["family"] == "tests"


@pytest.mark.parametrize("name", ["kruskal", "anova"])
def test_independent_omnibus_equals_the_engine(cases, name):
    q = cases.compare("score", by="group")
    data = q.data
    samples = [data.loc[data["group"] == g, "score"].to_numpy() for g in q.design.groups]
    expected = engine.omnibus_independent(samples, name)
    row = q.test(name).table.iloc[0]
    assert (row["statistic"], row["p"], row["n"]) == pytest.approx((expected.statistic, expected.p_value, 30))
    size = "epsilon_squared" if name == "kruskal" else "eta_squared"
    assert row[size] == pytest.approx(q.estimate(size, ci=None).table["estimate"].item())


def test_omnibus_planted_effects(methods, cases):
    assert _eeg(methods).test("friedman").table["significant"].item()
    assert not cases.compare("age", by="group").test("kruskal").table["significant"].item()


def test_omnibus_refusals(crossover, methods, cases):
    with pytest.raises(
        ValueError, match=r"friedman needs at least 3 groups, but 'condition' has 2.*\['rm_anova'\]"
    ):
        crossover.compare("score", by="condition").test("friedman")
    with pytest.raises(ValueError, match=r"friedman is for paired comparisons.*\['kruskal', 'anova'\]"):
        cases.compare("score", by="group").test("friedman")
    with pytest.raises(ValueError, match="friedman has no direction"):
        _eeg(methods).test("friedman", alternative="less")
    with pytest.raises(ValueError, match="friedman takes no `offset`"):
        _eeg(methods).test("friedman", offset=1.0)
    with pytest.raises(ValueError, match="mean_diff is a pair estimate, not an effect size of friedman"):
        _eeg(methods).test("friedman", effect_sizes="mean_diff")
    with pytest.raises(ValueError, match="a distribution question has no factor to compare"):
        cases.distribution("score").test("kruskal")


# -- Cluster permutation -----------------------------------------------------------------------


def test_paired_cluster_equals_the_engine():
    study = datasets.simulation_benchmark(n_regions=8, n_runs=2, n_boot=2)
    q = study.compare_along("accuracy", by="method", along="snr", reduce={"run": "mean"}, reference="wcset")
    r = q.test("cluster_permutation", n_permutations=200, alternative="greater")
    pair = q.pair_data("wcset", "a")
    x = pair.pivot(index="region", columns="snr", values="wcset").to_numpy()
    y = pair.pivot(index="region", columns="snr", values="a").to_numpy()
    expected = engine.cluster_permutation(x, y, paired=True, n_permutations=200, tail=1, seed=0)
    rows = r.table[r.table["b"] == "a"]
    assert len(rows) == len(expected.clusters)
    np.testing.assert_allclose(rows["mass"], expected.masses)
    np.testing.assert_allclose(rows["p"], expected.p_values)
    coords = list(q.design.along_coordinates)
    assert rows["start"].tolist() == [coords[s] for s, _ in expected.clusters]
    np.testing.assert_allclose(r.curve("wcset", "a")["t"], expected.t_obs)
    assert r.method["alternative"] == "greater" and r.method["n_permutations"] == 200


def test_independent_cluster_equals_the_engine():
    study = datasets.longitudinal()
    q = study.compare_along("weight", by="group", along="week", reference="treated")
    r = q.test("cluster_permutation", n_permutations=300, cluster_alpha=0.1)
    pair = q.pair_data("treated", "control")
    x = pair[pair["group"] == "treated"].pivot(index="subject", columns="week", values="weight").to_numpy()
    y = pair[pair["group"] == "control"].pivot(index="subject", columns="week", values="weight").to_numpy()
    expected = engine.cluster_permutation(x, y, paired=False, n_permutations=300, cluster_alpha=0.1, seed=0)
    np.testing.assert_allclose(r.table["p"], expected.p_values)
    assert (r.table["n_a"].iloc[0], r.table["n_b"].iloc[0]) == expected.group_sizes


def test_cluster_planted_effect_is_in_the_late_weeks():
    study = datasets.longitudinal()
    planted = next(p for p in study.info.extra["planted"] if "along" in p)
    effect_weeks = {w for w, v in zip(planted["coordinates"], planted["value"], strict=True) if v != 0}
    r = study.compare_along("weight", by="group", along="week").test(
        "cluster_permutation", n_permutations=500
    )
    significant = r.table[r.table["significant"]]
    assert len(significant) >= 1
    for row in significant.to_dict("records"):
        assert row["start"] in effect_weeks and row["stop"] in effect_weeks  # never in the null weeks


def test_cluster_refusals():
    study = datasets.longitudinal(n_per_group=6)
    q = study.compare_along("weight", by="group", along="week")
    with pytest.raises(ValueError, match="compare_along question compares curves: use cluster_permutation"):
        q.test("welch")
    with pytest.raises(ValueError, match="cluster_permutation compares curves along a dimension"):
        study.compare("weight", by="group", subset={"week": 0}).test("cluster_permutation")
    with pytest.raises(ValueError, match="cluster_permutation reports no effect sizes"):
        q.test("cluster_permutation", effect_sizes="mean_diff")
    with pytest.raises(ValueError, match="cluster_permutation takes no `offset`"):
        q.test("cluster_permutation", offset=1.0)
    with pytest.raises(TypeError, match=r"takes no parameter \['n_boot'\]"):
        q.test("cluster_permutation", n_boot=10)


# -- Normality ---------------------------------------------------------------------------------


def test_normality_of_paired_differences(crossover):
    q = crossover.compare("score", by="condition")
    r = q.test("shapiro")
    pair = q.pair_data("drug", "placebo")
    expected = engine.normality(pair["drug"] - pair["placebo"], "shapiro")
    row = r.table.iloc[0]
    assert (row["a"], row["b"]) == ("drug", "placebo")
    assert (row["statistic"], row["p"], row["n"]) == pytest.approx((expected.statistic, expected.p_value, 24))
    assert r.method["correction"]["method"] == "none"
    assert r.correct("holm").method["correction"]["family"] == "pairs"


def test_normality_per_group_and_overall(cases):
    r = cases.compare("score", by="group").test("shapiro")  # independent: per group
    data = cases.compare("score", by="group").data
    expected = engine.normality(data.loc[data["group"] == "control", "score"], "shapiro")
    assert r.table.set_index("group").loc["control", "p"] == pytest.approx(expected.p_value)
    overall = cases.distribution("score").test("normaltest")
    assert len(overall.table) == 1 and overall.table["n"].item() == 30
    assert cases.distribution("score", by="group").test("shapiro").method["correction"]["family"] == "groups"


def test_normality_refusals(cases):
    with pytest.raises(ValueError, match="shapiro has no direction"):
        cases.distribution("score").test("shapiro", alternative="greater")
    with pytest.raises(ValueError, match="shapiro reports no effect sizes"):
        cases.distribution("score").test("shapiro", effect_sizes=("mean",))
