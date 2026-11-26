import pytest

from synaptome import datasets
from synaptome.questions import Distribution


@pytest.fixture(scope="module")
def study():
    return datasets.case_control(n_per_group=4)


def test_distribution_by_group(study):
    q = study.distribution("score", by="group")
    assert isinstance(q, Distribution)
    design = q.design
    assert design.paired is None
    assert design.pairs == ()
    assert design.n_per_group == {"control": 4, "patient": 4}
    assert "(distribution)" in repr(design)
    assert q.title == "distribution of score by group"


def test_distribution_without_groups(study):
    q = study.distribution("score")
    assert q.by is None
    assert q.design.groups == ()
    assert q.data.columns.tolist() == ["subject", "score"]
    assert q.title == "distribution of score"


def test_distribution_rejects_pairs_and_unknown_factor(study):
    with pytest.raises(TypeError, match=r"unexpected role\(s\) \['reference'\]"):
        Distribution(study, "score", by="group", reference="control")
    with pytest.raises(ValueError, match="by='nope' is neither"):
        study.distribution("score", by="nope")


def test_distribution_needs_a_reduced_level():
    trials = datasets.repeated_trials(n_per_group=2, n_trials=2)
    q = trials.distribution("erp", by="group", subset={"time": 300})
    with pytest.raises(ValueError, match="subject-level factor"):
        _ = q.design
    ok = trials.distribution("erp", by="group", subset={"time": 300}, reduce={"trial": "mean"})
    assert ok.design.n_units == 4
