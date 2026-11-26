import numpy as np
import pandas as pd
import pytest

import synaptome as syn
from synaptome import datasets

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")


@pytest.fixture(scope="module")
def cases():
    return datasets.case_control(n_per_group=10)


def test_vs_orients_on_the_reference(cases):
    q = cases.compare("score", by="group")  # pair (control, patient): control - patient
    e = q.estimate("mean_diff")
    row = e.table.iloc[0]
    vs = e.vs(reference="patient").iloc[0]
    assert (vs["reference"], vs["competitor"]) == ("patient", "control")
    assert vs["estimate"] == pytest.approx(-row["estimate"])
    assert (vs["ci_low"], vs["ci_high"]) == pytest.approx((-row["ci_high"], -row["ci_low"]))
    assert (vs["n_reference"], vs["n_competitor"]) == (row["n_b"], row["n_a"])
    same = e.vs(reference="control").iloc[0]
    assert same["estimate"] == pytest.approx(row["estimate"])


def test_vs_with_lower_is_better(cases):
    q = cases.compare("score", by="group", reference="patient", higher_is_better=False)
    e = q.estimate("mean_diff")
    row, vs = e.table.iloc[0], e.vs().iloc[0]
    assert vs["estimate"] == pytest.approx(-row["estimate"])  # positive = patient better = lower score
    assert (vs["ci_low"], vs["ci_high"]) == pytest.approx((-row["ci_high"], -row["ci_low"]))


def test_vs_complement_for_cles(cases):
    e = cases.compare("score", by="group").estimate("cles", ci="bootstrap", n_boot=100, interval="percentile")
    row, vs = e.table.iloc[0], e.vs(reference="patient").iloc[0]
    assert vs["estimate"] == pytest.approx(1 - row["estimate"])
    assert (vs["ci_low"], vs["ci_high"]) == pytest.approx((1 - row["ci_high"], 1 - row["ci_low"]))
    assert "bias" not in vs.index


def test_vs_reciprocal_for_odds_ratio():
    s = syn.Study()
    rng = np.random.default_rng(1)
    n = 40
    s.add(
        "ok",
        pd.DataFrame(
            {
                "subject": np.repeat([f"s{i:02d}" for i in range(n)], 2),
                "cond": ["u", "v"] * n,
                "ok": (rng.random(2 * n) < np.tile([0.7, 0.4], n)),
            }
        ),
        level="subject",
    )
    e = s.compare("ok", by="cond").estimate("odds_ratio")
    row, vs = e.table.iloc[0], e.vs(reference="v").iloc[0]
    assert vs["estimate"] == pytest.approx(1 / row["estimate"])
    assert (vs["ci_low"], vs["ci_high"]) == pytest.approx((1 / row["ci_high"], 1 / row["ci_low"]))


def test_vs_keeps_only_rows_with_the_reference():
    study = datasets.simulation_benchmark(n_regions=4, n_runs=2, n_boot=2)
    q = study.compare("accuracy", by="method", subset={"snr": 10}, reduce={"run": "mean"})
    e = q.estimate("mean_diff")
    assert len(e.table) == 3
    vs = e.vs(reference="wcset")
    assert vs["competitor"].tolist() == ["a", "b"]
    assert (vs["reference"] == "wcset").all()


def test_vs_refusals(cases):
    group = cases.compare("score", by="group").estimate("mean")
    with pytest.raises(ValueError, match="vs\\(\\) compares pairs; mean is a per-group estimate"):
        group.vs()
    pair = cases.compare("score", by="group").estimate("mean_diff")
    with pytest.raises(ValueError, match="vs\\(\\) needs a reference"):
        pair.vs()
    with pytest.raises(ValueError, match="No pair of this result involves 'nobody'"):
        pair.vs(reference="nobody")


# -- verify -------------------------------------------------------------------------------------


@pytest.fixture
def study():
    return datasets.crossover(n_subjects=6)


def test_verify_true_on_unchanged_data(study):
    e = study.compare("score", by="condition").estimate("mean_diff")
    assert study.verify(e)
    assert study.copy().verify(e)
    study.variables.define("note", level="subject", scale="ratio")
    study.add("note", pd.DataFrame({"subject": ["s01"], "note": [1.0]}))
    assert study.verify(e)  # an unrelated variable changes nothing


def test_verify_false_after_a_value_changes(study):
    e = study.compare("score", by="condition").estimate("mean_diff")
    study.add(
        "score", pd.DataFrame({"subject": ["s01"], "condition": ["drug"], "score": [0.0]}), overwrite=True
    )
    assert not study.verify(e)


def test_verify_false_when_the_question_no_longer_resolves(study):
    e = study.compare("score", by="condition").estimate("mean_diff")
    smaller = study.drop(variables="score")
    assert not smaller.verify(e)


def test_verify_needs_a_result(study):
    with pytest.raises(TypeError, match="verify\\(\\) takes a result"):
        study.verify("result")
