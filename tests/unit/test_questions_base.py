import datetime as dt
import json

import pytest

from synaptome import datasets
from synaptome.questions import Compare, CompareAlong, Distribution, Question, question_from_dict


@pytest.fixture(scope="module")
def study():
    return datasets.method_comparison(n_subjects=5, n_sources=20, n_missing=1)


def make(study, **kwargs):
    roles = {"by": "method", "subset": {"sensors": "eeg"}, "reduce": {"source": "median"}, **kwargs}
    return study.compare("error", **roles)


def test_fields_and_defaults(study):
    q = make(study)
    assert isinstance(q, Compare) and isinstance(q, Question)
    assert q.outcome == "error"
    assert q.subset == {"sensors": "eeg"}
    assert q.reduce == {"source": "median"}
    assert q.unit is None
    assert q.status == "exploratory"
    assert q.description == ""
    assert q.title == "error by method (sensors=eeg)"
    assert q.higher_is_better is True
    assert q.specified_at.tzinfo is not None
    assert (dt.datetime.now(dt.timezone.utc) - q.specified_at).total_seconds() < 60
    assert q.study is study


def test_given_title_status_and_time(study):
    q = make(study, title="Main claim", description="Is proposed better?", status="primary")
    assert (q.title, q.description, q.status) == ("Main claim", "Is proposed better?", "primary")
    when = Compare(study, "error", by="method", specified_at="2026-11-26T08:00:00")
    assert when.specified_at == dt.datetime(2026, 11, 26, 8, tzinfo=dt.timezone.utc)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"status": "final"}, ValueError, r"Unknown status 'final'"),
        ({"title": " "}, ValueError, "`title` must be a non-empty string"),
        ({"description": 3}, TypeError, "`description` must be a string"),
        ({"subset": ["eeg"]}, TypeError, "`subset` must be a dict"),
        ({"subset": {"sensors": {"from": 1}}}, ValueError, r"written \{'between': \[low, high\]\}"),
        ({"subset": {"sensors": slice(0, 3, 2)}}, ValueError, "can't have a step"),
        ({"reduce": {"source": "avg"}}, ValueError, "Unknown reducer 'avg'"),
        ({"higher_is_better": "no"}, TypeError, "`higher_is_better` must be True or False"),
    ],
)
def test_invalid_fields(study, kwargs, error, match):
    with pytest.raises(error, match=match):
        make(study, **kwargs)


def test_unknown_outcome_and_missing_roles(study):
    with pytest.raises(KeyError, match="nope"):
        study.compare("nope", by="method")
    with pytest.raises(TypeError, match="Compare needs `by`"):
        Compare(study, "error")
    with pytest.raises(TypeError, match=r"unexpected role\(s\) \['along'\]"):
        Compare(study, "error", by="method", along="depth_bin")


def test_read_only_and_data_is_a_copy(study):
    q = make(study)
    with pytest.raises(AttributeError, match="Questions are read-only"):
        q.outcome = "bias"
    data = q.data
    data["error"] = 0.0
    assert (q.data["error"] != 0.0).all()


def test_resolved_once(study):
    q = make(study)
    assert q.design is q.design
    assert q.data_key == q.data_key


def test_round_trip_through_json_rebuilds_the_same_data(study):
    q = make(
        study,
        reference="proposed",
        higher_is_better=False,
        title="Main",
        status="primary",
        subset={"sensors": "eeg", "subject": ["s01", "s02", "s03"]},
    )
    spec = json.loads(json.dumps(q.to_dict()))
    assert spec["kind"] == "compare"
    rebuilt = study.question(spec)
    assert rebuilt.to_dict() == q.to_dict()
    assert rebuilt.data_key == q.data_key
    assert rebuilt.specified_at == q.specified_at
    assert study.question(q).data_key == q.data_key
    assert Question.from_dict(spec, study).data_key == q.data_key


def test_slices_and_at_reducers_round_trip(study):
    along = study.compare_along(
        "error_depth", by="method", along="depth_bin", subset={"depth_bin": slice(10, None), "sensors": "mag"}
    )
    spec = json.loads(json.dumps(along.to_dict()))
    assert spec["subset"]["depth_bin"] == {"between": [10, None]}
    rebuilt = question_from_dict(spec, study)
    assert isinstance(rebuilt, CompareAlong)
    assert rebuilt.subset["depth_bin"] == slice(10, None)
    assert rebuilt.data_key == along.data_key
    at = study.compare(
        "error_depth", by="method", subset={"sensors": "eeg"}, reduce={"depth_bin": ("at", 5.0)}
    )
    spec = json.loads(json.dumps(at.to_dict()))
    assert spec["reduce"] == {"depth_bin": ["at", 5.0]}
    assert study.question(spec).data_key == at.data_key


def test_pairs_round_trip(study):
    q = make(study, pairs=[("proposed", "baseline")])
    rebuilt = study.question(json.loads(json.dumps(q.to_dict())))
    assert rebuilt.pairs == [("proposed", "baseline")]
    assert rebuilt.design.pairs == (("proposed", "baseline"),)


def test_distribution_round_trip_and_unknown_kind(study):
    q = study.distribution("error", by="sensors", reduce={"source": "median", "method": "mean"})
    rebuilt = study.question(q.to_dict())
    assert isinstance(rebuilt, Distribution)
    assert rebuilt.data_key == q.data_key
    with pytest.raises(ValueError, match="Unknown question kind 'associate'"):
        study.question({**q.to_dict(), "kind": "associate"})


def test_repr(study):
    text = repr(make(study, reference="proposed"))
    assert text.startswith("Compare('error', by='method', reference='proposed'")
    assert "subset={'sensors': 'eeg'}" in text
    assert text.endswith("-- 'error by method (sensors=eeg)'")
