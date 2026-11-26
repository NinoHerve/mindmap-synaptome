import datetime as dt

import pandas as pd
import pytest

import synaptome as syn
from synaptome import datasets
from synaptome.study import Protocol
from synaptome.study.protocol import Registration

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")


@pytest.fixture
def study():
    return datasets.crossover(n_subjects=6)


def test_add_and_rebuild(study):
    q = study.compare("score", by="condition", title="Score", status="secondary")
    before = dt.datetime.now(dt.timezone.utc)
    reg = study.protocol.add_question(q)
    assert isinstance(reg, Registration) and reg.status == "secondary"
    assert before <= reg.registered_at <= dt.datetime.now(dt.timezone.utc)
    again = study.protocol.questions["Score"]
    assert again is not study.protocol.questions["Score"]  # rebuilt on each access
    assert again.to_dict() == {**q.to_dict(), "status": "secondary"}
    assert again.data_key == q.data_key
    assert list(study.protocol.questions) == ["Score"] and len(study.protocol.questions) == 1
    hr = study.compare("heart_rate", by="condition")
    assert study.protocol.add_question(hr, status="primary").status == "primary"
    table = study.protocol.registrations()
    assert list(table.columns) == ["title", "kind", "outcome", "status", "registered_at"]
    assert table["outcome"].tolist() == ["score", "heart_rate"]


def test_questions_can_be_registered_before_any_value():
    s = syn.Study()
    s.units.define("subject")
    s.variables.define("group", level="subject", dtype="category", categories=("a", "b"))
    s.variables.define("y", level="subject", scale="ratio")
    s.protocol.add_question(s.compare("y", by="group", title="y by group"))
    assert "y by group" in s.protocol.questions
    s.add_units("subject", pd.DataFrame({"subject": ["s1", "s2", "s3", "s4"], "group": ["a", "a", "b", "b"]}))
    s.add("y", pd.DataFrame({"subject": ["s1", "s2", "s3", "s4"], "y": [1.0, 2.0, 3.0, 4.0]}))
    assert s.protocol.questions["y by group"].design.n_units == 4


def test_duplicates_replacements_and_removals(study):
    q = study.compare("score", by="condition", title="Score")
    first = study.protocol.add_question(q, "primary")
    with pytest.raises(ValueError, match=r"'Score' is already registered .* replace=True and a reason"):
        study.protocol.add_question(q)
    with pytest.raises(ValueError, match="needs a `reason`"):
        study.protocol.add_question(q, replace=True)
    with pytest.raises(ValueError, match="`reason` explains an amendment"):
        study.protocol.add_question(study.compare("score", by="condition", title="Other"), reason="why")
    with pytest.raises(ValueError, match="No question 'Nope' to replace"):
        nope = study.compare("score", by="condition", title="Nope")
        study.protocol.add_question(nope, replace=True, reason="x")
    pilot = {"subject": ["s01", "s02", "s03"]}
    narrower = study.compare("score", by="condition", title="Score", subset=pilot)
    second = study.protocol.add_question(narrower, replace=True, reason="pilot subjects only")
    assert second.registered_at > first.registered_at
    assert second.status == "primary"  # kept from the registration
    assert study.protocol.questions["Score"].subset == {"subject": ["s01", "s02", "s03"]}
    study.protocol.remove_question("Score", reason="dropped")
    assert "Score" not in study.protocol.questions
    log = study.protocol.amendments
    assert [(a["action"], a["reason"]) for a in log] == [
        ("replace", "pilot subjects only"),
        ("remove", "dropped"),
    ]
    assert log[0]["spec"]["subset"] == {} and log[0]["registered_at"] == first.registered_at.isoformat()
    log.clear()
    assert len(study.protocol.amendments) == 2  # a copy
    study.protocol.add_question(study.compare("score", by="condition", title="Other"))
    with pytest.raises(ValueError, match="needs a `reason`"):
        study.protocol.remove_question("Other", reason=" ")
    with pytest.raises(KeyError, match="No question 'Gone' in the protocol"):
        study.protocol.remove_question("Gone", reason="x")


def test_refusals(study):
    with pytest.raises(TypeError, match="add_question takes a question"):
        study.protocol.add_question({"title": "x"})
    with pytest.raises(ValueError, match="Unknown status 'main'"):
        study.protocol.add_question(study.compare("score", by="condition"), status="main")
    with pytest.raises(KeyError, match=r"No question 'x' in the protocol\. Registered: \[\]"):
        study.protocol.questions["x"]


def test_match_ignores_wording_not_the_analysis(study):
    study.protocol.add_question(study.compare("score", by="condition", title="Score"), "primary")

    def ask(**kwargs):
        return study.protocol.match(study.compare("score", by="condition", **{"title": "Score", **kwargs}))

    assert ask(description="new words") and ask(status="exploratory")
    assert ask(reference="drug") is None and ask(title="Other") is None


def test_binding_and_unbound_protocols(study):
    free = Protocol(planned_n=10)
    free.add_question(study.compare("score", by="condition", title="Score"))
    with pytest.raises(ValueError, match="isn't attached to a study"):
        free.questions["Score"]
    study.protocol = free
    assert study.protocol.questions["Score"].study is study
    copy = study.copy()
    assert copy.protocol.questions["Score"].study is copy
    with pytest.raises(TypeError, match="`protocol` must be a Protocol"):
        study.protocol = {"planned_n": 3}
    assert "questions" not in free.to_dict() and free.to_dict()["amendments"] == []
    restored = Protocol.from_dict(free.to_dict(), [r.to_dict() for r in [free.registration("Score")]])
    assert restored.registration("Score") == free.registration("Score")
