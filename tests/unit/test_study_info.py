import datetime as dt
import json

import pytest

from synaptome.study import Arm, Person, Protocol, StudyInfo

# -- StudyInfo --------------------------------------------------------------------


def test_defaults():
    info = StudyInfo()
    assert info.title == "Untitled study"
    assert info.investigators == []
    assert info.status is None


def test_investigators_accept_names_dicts_and_persons():
    info = StudyInfo(investigators=["Ada", {"name": "Bob", "orcid": "0000-0001"}, Person("Cy", role="PI")])
    assert [p.name for p in info.investigators] == ["Ada", "Bob", "Cy"]
    assert info.investigators[1].orcid == "0000-0001"
    assert StudyInfo(investigators="Solo").investigators == [Person("Solo")]


def test_dates_accept_iso_strings_and_are_ordered():
    info = StudyInfo(start_date="2026-01-01", end_date=dt.date(2026, 6, 30))
    assert info.start_date == dt.date(2026, 1, 1)
    with pytest.raises(ValueError, match="before start_date"):
        info.end_date = "2025-12-31"


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("title", "", ValueError),
        ("status", "paused", ValueError),
        ("keywords", [1, 2], TypeError),
        ("extra", {"x": object()}, TypeError),
        ("investigators", [3], TypeError),
        ("start_date", 20260101, TypeError),
    ],
)
def test_invalid_values_are_rejected_on_assignment(field, value, error):
    info = StudyInfo()
    with pytest.raises(error):
        setattr(info, field, value)


def test_update_sets_fields_and_rejects_unknown():
    info = StudyInfo().update(license="CC-BY-4.0", keywords="eeg", status="ongoing")
    assert info.license == "CC-BY-4.0"
    assert info.keywords == ["eeg"]
    with pytest.raises(TypeError, match="extra"):
        info.update(sponsor="X")


def test_info_round_trip_through_json():
    info = StudyInfo(
        title="T",
        investigators=[Person("Ada", affiliation="Uni")],
        start_date="2026-01-01",
        status="completed",
        extra={"grant": 42},
    )
    restored = StudyInfo.from_dict(json.loads(json.dumps(info.to_dict())))
    assert restored == info


# -- Protocol ---------------------------------------------------------------------


def test_protocol_arms_and_round_trip():
    protocol = Protocol(
        arms=["placebo", {"name": "drug", "description": "10 mg"}],
        assignment="1:1 block randomization",
        inclusion="age >= 18",
        planned_n={"placebo": 60, "drug": 60},
    )
    assert protocol.arms == [Arm("placebo"), Arm("drug", "10 mg")]
    assert protocol.inclusion == ["age >= 18"]
    restored = Protocol.from_dict(json.loads(json.dumps(protocol.to_dict())))
    assert restored == protocol


def test_protocol_validation():
    with pytest.raises(ValueError, match="Duplicate arm"):
        Protocol(arms=["a", "a"])
    with pytest.raises(ValueError, match="planned_n"):
        Protocol(planned_n=0)
    with pytest.raises(ValueError, match="planned_n"):
        Protocol(planned_n={"a": 1.5})
    with pytest.raises(TypeError, match="Unknown Protocol"):
        Protocol().update(budget=1)
