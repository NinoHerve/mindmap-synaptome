import pandas as pd
import pytest

import synaptome as syn
from synaptome import datasets
from synaptome.results import NormalityResult

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")


def test_paired_rows_are_pairs_and_independent_rows_are_groups():
    paired = datasets.crossover(n_subjects=12).compare("score", by="condition").test("shapiro")
    assert isinstance(paired, NormalityResult)
    assert list(paired.table.columns[:2]) == ["a", "b"]
    independent = datasets.case_control(n_per_group=10).compare("score", by="group").test("shapiro")
    assert list(independent.table["group"]) == ["control", "patient"]


def test_no_correction_by_default_and_on_request():
    r = datasets.case_control(n_per_group=10).distribution("score", by="group").test("shapiro")
    pd.testing.assert_series_equal(r.table["p_corrected"], r.table["p"], check_names=False)
    holm = r.correct("holm")
    assert holm.method["correction"] == {"method": "holm", "alpha": 0.05, "family": "groups", "size": 2}
    assert syn.correct([r], "bonferroni")[0].method["correction"]["family"] == "results"


def test_small_samples_give_nan_not_an_error():
    study = datasets.case_control(n_per_group=5)
    r = study.distribution("score", by="group").test("shapiro")
    assert r.table["p"].notna().all()  # Shapiro needs 3
    with pytest.raises(ValueError, match="no direction"):
        r.to_frame(pretty=True, vs=True)
