import pytest

from synaptome import datasets
from synaptome.questions import CompareAlong


def test_paired_curves_and_complete_units():
    study = datasets.method_comparison(n_subjects=5, n_sources=30, n_missing=2, n_depth_bins=3)
    q = study.compare_along("error_depth", by="method", along="depth_bin", subset={"sensors": "eeg"})
    assert isinstance(q, CompareAlong)
    design = q.design
    assert design.along == "depth_bin"
    assert design.along_coordinates == (8.3, 25.0, 41.7)
    assert design.paired
    pair = q.pair_data("proposed", "alternative")
    assert pair.columns.tolist() == ["subject", "depth_bin", "proposed", "alternative"]
    assert pair.groupby("subject").size().eq(3).all()
    assert pair["subject"].nunique() == design.n_per_pair[("alternative", "proposed")] == 3
    assert q.data.columns.tolist() == ["subject", "method", "depth_bin", "error_depth"]


def test_independent_curves_keep_complete_units():
    study = datasets.longitudinal(n_per_group=6, missing=0.3, seed=5)
    q = study.compare_along("weight", by="group", along="week")
    assert not q.design.paired
    rows = q.pair_data("control", "treated")
    complete = rows.groupby("subject")["week"].nunique()
    assert (complete == 7).all()
    assert q.design.n_per_pair[("control", "treated")] == rows["subject"].nunique()
    assert rows["subject"].nunique() < q.design.n_units  # some subjects miss a visit
    assert q.title == "weight by group along week"


def test_along_required_and_distinct_from_by():
    study = datasets.longitudinal(n_per_group=2)
    with pytest.raises(TypeError, match="CompareAlong needs `along`"):
        CompareAlong(study, "weight", by="group")
    crossover = datasets.crossover(n_subjects=3)
    with pytest.raises(ValueError, match=r"along='condition' can't also be the question's `by`"):
        crossover.compare_along("score", by="condition", along="condition")


def test_along_needs_two_coordinates():
    study = datasets.longitudinal(n_per_group=2, missing=0.0)
    q = study.compare_along("weight", by="group", along="week", subset={"week": 0})
    with pytest.raises(ValueError, match="along='week' has 1 coordinate left"):
        _ = q.design
