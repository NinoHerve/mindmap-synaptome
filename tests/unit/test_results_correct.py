import numpy as np
import pandas as pd
import pytest

import synaptome as syn
from synaptome import datasets, engine

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")

SENSORS = ("eeg", "mag", "grad")


@pytest.fixture(scope="module")
def per_sensor():
    study = datasets.method_comparison()
    results = []
    for sensors in SENSORS:
        q = study.compare(
            "error",
            by="method",
            reference="proposed",
            subset={"sensors": sensors},
            reduce={"source": "median"},
            higher_is_better=False,
            title=f"error, {sensors}",
        )
        results.append(q.test("wilcoxon", alternative="less"))
    return results


def test_one_family_across_results(per_sensor):
    before = [r.table for r in per_sensor]
    out = syn.correct(per_sensor, "holm")
    pooled = np.concatenate([r.table["p"] for r in per_sensor])
    corrected, significant = engine.correct_pvalues(pooled, "holm", 0.05)
    np.testing.assert_allclose(np.concatenate([r.table["p_corrected"] for r in out]), corrected)
    assert np.concatenate([r.table["significant"] for r in out]).tolist() == significant.tolist()
    for r, b in zip(per_sensor, before, strict=True):
        pd.testing.assert_frame_equal(r.table, b)  # originals untouched
    family = out[0].method["correction"]
    assert family == {
        "method": "holm",
        "alpha": 0.05,
        "family": "results",
        "size": 6,
        "members": ["error, eeg", "error, mag", "error, grad"],
    }
    assert all(r.method["correction"] == family for r in out)
    assert [r.title for r in out] == family["members"]


def test_the_manuscript_claim(per_sensor):
    """Proposed beats the baseline in EEG and MAG, not in GRAD (planted), Holm over the three."""
    out = syn.correct(per_sensor, "holm")
    verdicts = [r.vs().set_index("competitor").loc["baseline", "significant"] for r in out]
    assert verdicts == [True, True, False]


def test_pooled_correction_is_stricter_than_per_result(per_sensor):
    alone = per_sensor[0].table["p_corrected"].to_numpy()
    pooled = syn.correct(per_sensor, "bonferroni")[0].table["p_corrected"].to_numpy()
    assert np.all(pooled >= alone)


def test_nan_p_values_stay_out_of_the_family():
    s = syn.Study()
    s.add(
        "x",
        pd.DataFrame(
            {
                "subject": np.repeat(["a", "b", "c", "d", "e"], 2),
                "cond": ["u", "v"] * 5,
                "x": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0],
            }
        ),
        level="subject",
    )
    flat = s.compare("x", by="cond").test("wilcoxon", effect_sizes=())  # every difference is 0
    other = datasets.crossover(n_subjects=8).compare("score", by="condition").test("wilcoxon")
    out = syn.correct([flat, other], "bonferroni")
    assert np.isnan(out[0].table["p_corrected"].item())
    assert out[1].table["p_corrected"].item() == pytest.approx(other.table["p"].item())
    assert out[0].method["correction"]["size"] == 1


def test_refusals(per_sensor):
    with pytest.raises(ValueError, match="correct\\(\\) needs at least one result"):
        syn.correct([])
    estimate = per_sensor[0].question.estimate("median")
    with pytest.raises(TypeError, match=r"correct\(\) takes test results.*got EstimateResult"):
        syn.correct([per_sensor[0], estimate])
    with pytest.raises(ValueError, match="A result is listed twice"):
        syn.correct([per_sensor[0], per_sensor[0]])
    with pytest.raises(ValueError, match="Unknown correction method 'sidak'"):
        syn.correct(per_sensor, "sidak")


def test_omnibus_and_normality_results_join_a_family(per_sensor):
    q = per_sensor[0].question
    omnibus, normality = q.test("friedman"), q.test("shapiro")
    out = syn.correct([per_sensor[0], omnibus, normality], "holm")
    pooled = np.concatenate([per_sensor[0].table["p"], omnibus.table["p"], normality.table["p"]])
    np.testing.assert_allclose(
        np.concatenate([r.table["p_corrected"] for r in out]), engine.correct_pvalues(pooled, "holm")[0]
    )
    assert out[0].method["correction"]["size"] == len(pooled)
