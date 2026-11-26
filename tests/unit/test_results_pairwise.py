import numpy as np
import pandas as pd
import pytest

import synaptome as syn
from synaptome import datasets, engine
from synaptome.results import PairwiseResult

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")


@pytest.fixture(scope="module")
def methods():
    return datasets.method_comparison()


@pytest.fixture(scope="module")
def mag(methods):
    q = methods.compare("error", by="method", subset={"sensors": "mag"}, reduce={"source": "median"})
    return q.test("wilcoxon")


# -- correct -----------------------------------------------------------------------------------


def test_correct_equals_the_engine_and_leaves_the_original(mag):
    before = mag.table
    r = mag.correct("bonferroni", alpha=0.01)
    corrected, significant = engine.correct_pvalues(before["p"], "bonferroni", 0.01)
    np.testing.assert_allclose(r.table["p_corrected"], corrected)
    assert r.table["significant"].tolist() == significant.tolist()
    assert r.method["correction"] == {"method": "bonferroni", "alpha": 0.01, "family": "pairs", "size": 3}
    pd.testing.assert_frame_equal(mag.table, before)
    assert mag.method["correction"]["method"] == "holm"
    assert isinstance(r, PairwiseResult) and r.question is mag.question
    assert r.data_key == mag.data_key and r.computed_at == mag.computed_at


def test_correct_keeps_alpha_by_default(mag):
    assert mag.correct("none").alpha == mag.alpha == 0.05
    np.testing.assert_allclose(mag.correct("none").table["p_corrected"], mag.table["p"])


# -- vs ----------------------------------------------------------------------------------------


def test_vs_flips_effects_and_the_hypothesis():
    study = datasets.crossover(n_subjects=12)
    q = study.compare("score", by="condition", reference="drug")  # pair (drug, placebo): drug - placebo
    r = q.test("paired_ttest", alternative="greater", offset=1.0)
    row, vs = r.table.iloc[0], r.vs(reference="placebo").iloc[0]
    assert (row["a"], row["b"]) == ("drug", "placebo")
    assert (vs["reference"], vs["competitor"]) == ("placebo", "drug")
    assert (vs["alternative"], vs["offset"]) == ("less", -1.0)
    assert vs["p"] == row["p"] and vs["p_corrected"] == row["p_corrected"]
    assert vs["mean_diff"] == pytest.approx(-row["mean_diff"])
    assert (vs["mean_diff_ci_low"], vs["mean_diff_ci_high"]) == pytest.approx(
        (-row["mean_diff_ci_high"], -row["mean_diff_ci_low"])
    )
    assert vs["hedges_gz"] == pytest.approx(-row["hedges_gz"])
    assert "statistic" not in vs.index and vs["df"] == row["df"]
    same = r.vs().iloc[0]
    assert (same["alternative"], same["offset"], same["mean_diff"]) == ("greater", 1.0, row["mean_diff"])


def test_vs_with_lower_is_better_and_independent_counts():
    study = datasets.case_control(n_per_group=10)
    q = study.compare("score", by="group", higher_is_better=False)
    r = q.test("mannwhitneyu", alternative="less")  # pair (control, patient)
    row, vs = r.table.iloc[0], r.vs(reference="patient").iloc[0]
    assert (row["a"], row["b"]) == ("control", "patient")
    # reference is b: reoriented once by the swap, once by lower-is-better: unchanged
    assert vs["alternative"] == "less" and vs["rank_biserial"] == pytest.approx(row["rank_biserial"])
    assert (vs["n_reference"], vs["n_competitor"]) == (row["n_b"], row["n_a"])


def test_vs_bootstrap_flips_by_the_estimator():
    study = datasets.case_control(n_per_group=10)
    q = study.compare("score", by="group")
    r = q.test("bootstrap", estimator="cles", n_boot=100, interval="percentile", alternative="greater")
    row, vs = r.table.iloc[0], r.vs(reference="patient").iloc[0]
    assert vs["cles"] == pytest.approx(1 - row["cles"])
    assert (vs["alternative"], vs["offset"]) == ("less", 0.5)
    assert not {"bias", "se", "z0"} & set(vs.index)


def test_vs_refusals(mag):
    with pytest.raises(ValueError, match="vs\\(\\) needs a reference"):
        mag.vs()
    with pytest.raises(ValueError, match="No pair of this result involves 'nobody'"):
        mag.vs(reference="nobody")


# -- differences and draws ---------------------------------------------------------------------


def test_differences(mag):
    assert ("baseline", "proposed") in zip(mag.table["a"], mag.table["b"], strict=True)
    d = mag.differences("baseline", "proposed")
    pair = mag.question.pair_data("baseline", "proposed")
    np.testing.assert_allclose(d["difference"], pair["baseline"] - pair["proposed"])
    assert list(d.columns) == ["subject", "baseline", "proposed", "difference"]
    with pytest.raises(ValueError, match="This result has 3 pairs: name one"):
        mag.differences()
    with pytest.raises(ValueError, match=r"The pair is \('baseline', 'proposed'\) in this result"):
        mag.differences("proposed", "baseline")
    with pytest.raises(ValueError, match=r"\('x', 'y'\) isn't a pair of this result"):
        mag.differences("x", "y")
    with pytest.raises(ValueError, match="draws\\(\\) is for the bootstrap test; wilcoxon has no draws"):
        mag.draws()


def test_differences_refused_for_independent_samples():
    r = datasets.case_control(n_per_group=5).compare("score", by="group").test("welch")
    with pytest.raises(ValueError, match="differences\\(\\) is for paired tests"):
        r.differences()


def test_draws_of_the_bootstrap_test():
    q = datasets.crossover(n_subjects=10).compare("score", by="condition")
    r = q.test("bootstrap", n_boot=60, interval="percentile")
    draws = r.draws()
    assert list(draws.columns) == ["a", "b", "draw", "value"] and len(draws) == 60
    a, b = r.table.loc[0, ["a", "b"]]
    pd.testing.assert_frame_equal(r.draws(a, b), draws)
    low, high = engine.bootstrap_interval(draws["value"], r.table.loc[0, "mean_diff"], 0.95, "percentile")
    assert (r.table.loc[0, "mean_diff_ci_low"], r.table.loc[0, "mean_diff_ci_high"]) == pytest.approx(
        (low, high)
    )


# -- storage -----------------------------------------------------------------------------------


def test_round_trip_with_extra_tables(tmp_path):
    study = datasets.crossover(n_subjects=10)
    r = study.compare("score", by="condition").test("bootstrap", n_boot=50, interval="percentile")
    path = r.save(tmp_path / "boot.synr")
    loaded = syn.load_result(path, study=study)
    assert isinstance(loaded, PairwiseResult)
    pd.testing.assert_frame_equal(loaded.table, r.table)
    pd.testing.assert_frame_equal(loaded.draws(), r.draws())
    assert loaded.method == r.method
    assert loaded.differences()["difference"].tolist() == r.differences()["difference"].tolist()
    assert study.verify(loaded)
    bare = syn.load_result(path)
    with pytest.raises(ValueError, match="loaded without its study"):
        bare.differences()
    assert bare.to_dict()["tables"] == ["draws"]


def test_round_trip_without_extra_tables(tmp_path, mag):
    loaded = syn.load_result(mag.save(tmp_path / "mag.synr"))
    pd.testing.assert_frame_equal(loaded.table, mag.table)
    assert loaded.to_dict()["tables"] == []
    assert loaded.correct("fdr_bh").method["correction"]["method"] == "fdr_bh"
