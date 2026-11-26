import numpy as np
import pandas as pd
import pytest

import synaptome as syn
from synaptome import datasets
from synaptome.plot import Plot

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")


@pytest.fixture(scope="module")
def methods():
    return datasets.method_comparison(n_sources=20)


def _ask(study, sensors, **kwargs):
    return study.compare(
        "error",
        by="method",
        reference="proposed",
        subset={"sensors": sensors},
        reduce={"source": "median"},
        higher_is_better=False,
        title=sensors.upper(),
        **kwargs,
    )


@pytest.fixture(scope="module")
def per_sensor(methods):
    return syn.correct(
        [_ask(methods, s).test("wilcoxon", alternative="less") for s in ("eeg", "mag", "grad")]
    )


# -- comparison --------------------------------------------------------------------------------


def test_comparison_brackets_follow_the_verdict(methods, per_sensor):
    grad = per_sensor[2]
    p = methods.plot.comparison(grad)
    verdicts = grad.vs().set_index("competitor")["significant"]
    assert len(p.artists["brackets"]) == int(verdicts.sum())  # only significant pairs
    everything = methods.plot.comparison(grad, show_ns=True)
    assert len(everything.artists["brackets"]) == len(verdicts)
    texts = [label.get_text() for _, label in everything.artists["brackets"]]
    assert "ns" in texts
    assert p.data["method"].tolist() == ["alternative", "baseline", "proposed"]


def test_comparison_annotations_against_the_result(methods, per_sensor):
    eeg = per_sensor[0]
    p = methods.plot.comparison(eeg, annotate=("stars", "p", "effect", "counts"))
    row = eeg.vs().set_index("competitor").loc["baseline"]
    pair = eeg.question.pair_data("proposed", "baseline")
    d = pair["baseline"] - pair["proposed"]  # lower is better: positive = proposed better
    text = p.data.attrs["annotations"]["baseline"]
    assert text.startswith("***  p < .001")
    assert f"r={row['rank_biserial']:+.2f}" in text
    assert text.endswith(f"{(d > 0).sum()}/{(d == 0).sum()}/{(d < 0).sum()}")
    with pytest.raises(ValueError, match=r"Unknown annotation key\(s\) \['color'\]"):
        methods.plot.comparison(eeg, annotate="color")
    with pytest.raises(ValueError, match="effect_size='cles' isn't in this result"):
        methods.plot.comparison(eeg, effect_size="cles")


def test_paired_units_are_joined(methods, per_sensor):
    p = methods.plot.comparison(per_sensor[0])
    assert len(p.artists["units"]) == 16  # one line per subject
    assert "units" not in methods.plot.comparison(per_sensor[0], connect=False).artists
    cases = datasets.case_control(n_per_group=8)
    r = cases.compare("score", by="group").test("welch")
    assert "units" not in cases.plot.comparison(r).artists
    with pytest.raises(ValueError, match="needs a paired comparison"):
        cases.plot.comparison(r, connect=True)


def test_comparison_defaults_match_the_test():
    crossover = datasets.crossover(n_subjects=10)
    q = crossover.compare("score", by="condition")
    t = crossover.plot.comparison(q.test("paired_ttest"), kind="point")
    means = t.points.groupby("condition")["value"].mean()
    np.testing.assert_allclose(t.data["center"], means.loc[t.data["condition"]])
    w = crossover.plot.comparison(q.test("wilcoxon"), kind="point")
    medians = w.points.groupby("condition")["value"].median()
    np.testing.assert_allclose(w.data["center"], medians.loc[w.data["condition"]])
    box = crossover.plot.comparison(q.test("wilcoxon"))
    assert box.kind == "comparison" and box.artists["boxes"]


# -- refusals ----------------------------------------------------------------------------------


def test_stale_and_detached_results_are_refused(tmp_path):
    study = datasets.crossover(n_subjects=6)
    r = study.compare("score", by="condition").test("wilcoxon")
    assert isinstance(r.plot(), Plot)
    path = r.save(tmp_path / "r.synr")
    study.add(
        "score", pd.DataFrame({"subject": ["s01"], "condition": ["drug"], "score": [0.0]}), overwrite=True
    )
    with pytest.raises(ValueError, match="This result is out of date"):
        study.plot.comparison(r)
    with pytest.raises(ValueError, match="loaded without its study"):
        syn.load_result(path).plot()
    with pytest.raises(TypeError, match=r"plot.comparison\(\) draws a PairwiseResult, got EstimateResult"):
        study.plot.comparison(study.compare("score", by="condition").estimate("mean_diff"))


def test_a_loaded_result_draws_on_an_unchanged_study(tmp_path):
    study = datasets.crossover(n_subjects=6)
    r = study.compare("score", by="condition").test("wilcoxon")
    loaded = syn.load_result(r.save(tmp_path / "r.synr"))
    assert study.plot.comparison(loaded).data["n"].tolist() == [6, 6]


# -- differences -------------------------------------------------------------------------------


def test_differences_center_is_the_tests_estimate(methods, per_sensor):
    eeg = per_sensor[0]
    p = methods.plot.differences(eeg)
    row = eeg.vs().set_index("competitor").loc["baseline"]
    drawn = p.data.set_index("competitor").loc["baseline"]
    assert (drawn["center"], drawn["low"], drawn["high"]) == pytest.approx(
        (row["hodges_lehmann"], row["hodges_lehmann_ci_low"], row["hodges_lehmann_ci_high"])
    )
    values = p.points[p.points["competitor"] == "baseline"]["value"]
    pair = eeg.question.pair_data("proposed", "baseline")
    np.testing.assert_allclose(np.sort(values), np.sort(pair["baseline"] - pair["proposed"]))
    assert (values > 0).all()  # proposed is better for every subject (planted)


def test_differences_of_a_bootstrap_test_are_its_draws(methods):
    r = _ask(methods, "eeg").test("bootstrap", estimator="hodges_lehmann", n_boot=100, interval="percentile")
    p = methods.plot.differences(r)
    baseline = p.points[p.points["competitor"] == "baseline"]["value"].to_numpy()
    draws = r.draws("proposed", "baseline")["value"].to_numpy()
    np.testing.assert_allclose(np.sort(baseline), np.sort(-draws))  # turned: proposed better is positive
    assert p.data.attrs["bootstrap"]


def test_differences_refused_for_independent_samples():
    cases = datasets.case_control(n_per_group=8)
    with pytest.raises(ValueError, match="this comparison is independent"):
        cases.plot.differences(cases.compare("score", by="group").test("welch"))


# -- forest ------------------------------------------------------------------------------------


def test_forest_of_several_results(methods, per_sensor):
    p = methods.plot.estimate(per_sensor, effect_size="hodges_lehmann")
    assert p.data["label"].tolist()[:2] == ["EEG: proposed vs alternative", "EEG: proposed vs baseline"]
    assert len(p.data) == 6
    for r, (_, rows) in zip(per_sensor, p.data.groupby("title", sort=False), strict=True):
        oriented = r.vs()
        np.testing.assert_allclose(rows["center"], oriented["hodges_lehmann"])
        np.testing.assert_allclose(rows["low"], oriented["hodges_lehmann_ci_low"])
        assert rows["significant"].tolist() == oriented["significant"].tolist()
    assert [t.get_text() for t in p.ax.get_yticklabels()] == p.data["label"].tolist()
    assert p.ax.get_xlabel() == "HL shift (positive: reference better)"


def test_forest_refusals_and_log_axis(methods, per_sensor):
    est = _ask(methods, "eeg").estimate("mean_diff")
    with pytest.raises(
        ValueError,
        match=r"A forest draws one estimate; these results report \['hodges_lehmann', 'mean_diff'\]",
    ):
        methods.plot.estimate([per_sensor[0], est], effect_size="hodges_lehmann")
    with pytest.raises(ValueError, match="effect_size='cles' isn't in result"):
        methods.plot.estimate(per_sensor[0], effect_size="cles")
    s = syn.Study()
    rng = np.random.default_rng(1)
    s.add(
        "ok",
        pd.DataFrame(
            {
                "subject": np.repeat([f"s{i:02d}" for i in range(40)], 2),
                "cond": ["u", "v"] * 40,
                "ok": rng.random(80) < 0.5,
            }
        ),
        level="subject",
    )
    p = s.plot.estimate(s.compare("ok", by="cond").estimate("odds_ratio"))
    assert p.ax.get_xscale() == "log"


def test_group_and_along_estimates():
    cases = datasets.case_control(n_per_group=8)
    e = cases.compare("score", by="group").estimate("median")
    p = cases.plot.estimate(e)
    np.testing.assert_allclose(p.data["center"], e.table["estimate"])
    weights = datasets.longitudinal(n_per_group=6)
    along = weights.compare_along("weight", by="group", along="week").estimate("mean_diff")
    curve = along.plot()
    assert len(curve.artists["lines"]) == 1 and len(curve.data) == 7


# -- along, normality, omnibus -----------------------------------------------------------------


def test_along_marks_the_significant_clusters():
    weights = datasets.longitudinal()
    r = weights.compare_along("weight", by="group", along="week").test(
        "cluster_permutation", n_permutations=200
    )
    p = r.plot()
    significant = r.table[r.table["significant"]]
    bars = [a for a in p.artists["clusters"] if hasattr(a, "get_segments")]
    assert len(bars) == len(significant)
    for bar, row in zip(bars, significant.to_dict("records"), strict=True):
        (x0, _), (x1, _) = bar.get_segments()[0]
        assert (x0, x1) == (row["start"], row["stop"])
    assert set(p.data.columns) >= {"group", "week", "center", "low", "high"}
    diffs = weights.plot.differences(r)
    assert diffs.data["competitor"].nunique() == 1 and len(diffs.data) == 7  # one pair, every week


def test_normality_views(methods):
    q = _ask(methods, "eeg")
    p = q.test("shapiro").plot()
    assert p.data["label"].str.contains("proposed").any()
    qq = q.test("shapiro").plot(kind="qq")
    assert len(qq.artists["points"]) == 2
    with pytest.raises(ValueError, match="kind='violin' isn't supported"):
        q.test("shapiro").plot(kind="violin")
    skewed = syn.Study()
    rng = np.random.default_rng(0)
    skewed.add(
        "x",
        pd.DataFrame({"subject": [f"s{i}" for i in range(60)], "x": rng.exponential(1.0, 60)}),
        level="subject",
    )
    r = skewed.distribution("x").test("shapiro")
    assert r.table["significant"].item()
    legend = r.plot().ax.get_legend()
    assert legend.get_texts()[0].get_color() == "tab:red"


def test_omnibus_view(methods):
    q = methods.compare("error", by="method", subset={"sensors": "eeg"}, reduce={"source": "median"})
    p = q.test("friedman").plot()
    assert p.data.attrs["verdict"].startswith("Friedman test: χ²(2) = ")
    assert "Kendall's W = " in p.artists["text"].get_text()
    assert len(p.artists["units"]) == 16


def test_result_plot_dispatch(methods, per_sensor):
    assert per_sensor[0].plot().kind == "comparison"
    q = methods.compare("error", by="method", subset={"sensors": "eeg"}, reduce={"source": "median"})
    assert q.test("friedman").plot().kind == "omnibus"
    assert q.estimate("median").plot().kind == "estimate"
    with pytest.raises(ValueError, match="A description has no figure of its own"):
        q.describe().plot()


# -- image baselines (compared with `pytest --mpl`) --------------------------------------------


@pytest.fixture(scope="module")
def small():
    return datasets.method_comparison(n_subjects=8, n_sources=20)


@pytest.mark.mpl_image_compare(tolerance=15)
def test_image_comparison(small):
    return _ask(small, "eeg").test("wilcoxon").plot(annotate=("stars", "effect")).fig


@pytest.mark.mpl_image_compare(tolerance=15)
def test_image_forest(small):
    results = syn.correct([_ask(small, s).test("wilcoxon") for s in ("eeg", "mag", "grad")])
    return small.plot.estimate(results, effect_size="hodges_lehmann").fig


@pytest.mark.mpl_image_compare(tolerance=15)
def test_image_along():
    weights = datasets.longitudinal(n_per_group=10)
    r = weights.compare_along("weight", by="group", along="week").test(
        "cluster_permutation", n_permutations=100
    )
    return r.plot().fig
