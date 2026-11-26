import pandas as pd
import pytest

import synaptome as syn
from synaptome import datasets
from synaptome.results.timing import TIMINGS, timing

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")

SUBJECTS = [f"s{i}" for i in range(8)]


def _planned():
    """A study whose variables are defined, with no values yet."""
    s = syn.Study()
    s.units.define("subject")
    s.variables.define("group", level="subject", dtype="category", categories=("a", "b"))
    s.variables.define("site", level="subject", dtype="category", categories=("x", "y"))
    s.variables.define("y", level="subject", scale="ratio")
    return s


def _add_units(s):
    s.add_units(
        "subject",
        pd.DataFrame({"subject": SUBJECTS, "group": ["a", "b"] * 4, "site": ["x"] * 4 + ["y"] * 4}),
    )


def _add_y(s):
    s.add("y", pd.DataFrame({"subject": SUBJECTS, "y": [1.0, 2.5, 1.5, 3.0, 1.2, 2.8, 0.9, 3.3]}))


def test_registered_before_the_data():
    s = _planned()
    s.protocol.add_question(s.compare("y", by="group", title="y by group"), "primary")
    _add_units(s)
    _add_y(s)
    r = s.protocol.questions["y by group"].test("welch")
    assert r.timing["timing"] == "before data"
    assert r.timing["status"] == "primary"
    assert r.timing["variables"] == ["group", "y"]
    assert r.timing["registered_at"] < r.timing["first_data_at"]
    assert r.timing["first_data_at"] == s.first_added_at("group").isoformat()  # the earliest one read
    assert "Pre-specified (primary) on " in r.to_markdown() and r.to_markdown().endswith(", before data.")
    assert "timing: before data" in repr(r)


def test_a_variable_read_through_by_or_subset_counts():
    s = _planned()
    _add_units(s)  # group and site arrive first
    s.protocol.add_question(s.compare("y", by="group", title="by group"))
    _add_y(s)
    assert s.protocol.questions["by group"].estimate("mean_diff").timing["timing"] == "after data"
    s2 = _planned()
    _add_units(s2)
    s2.protocol.add_question(s2.compare("y", by="group", subset={"site": "x"}, title="site x"))
    _add_y(s2)
    t = s2.protocol.questions["site x"].describe().timing
    assert t["timing"] == "after data" and "site" in t["variables"]


def test_after_data_and_not_pre_specified():
    study = datasets.crossover(n_subjects=6)
    q = study.compare("score", by="condition", title="Score")
    assert q.test("wilcoxon").timing == {
        "timing": "not pre-specified",
        "status": None,
        "registered_at": None,
        "first_data_at": study.first_added_at("score").isoformat(),
        "variables": ["score"],  # condition is a dimension of score
    }
    study.protocol.add_question(q, "secondary")
    assert q.test("wilcoxon").timing["timing"] == "after data"
    other = study.compare("score", by="condition", title="Score", reference="placebo")
    assert other.test("wilcoxon").timing["timing"] == "not pre-specified"  # registered differently
    assert other.test("wilcoxon").to_markdown().endswith("Not pre-specified.")


def test_a_replacement_loses_before_data():
    s = _planned()
    s.protocol.add_question(s.compare("y", by="group", title="Q"), "primary")
    _add_units(s)
    _add_y(s)
    assert s.protocol.questions["Q"].test("welch").timing["timing"] == "before data"
    changed = s.compare("y", by="group", title="Q", subset={"site": "x"})
    s.protocol.add_question(changed, replace=True, reason="one site only")
    assert s.protocol.questions["Q"].test("welch").timing["timing"] == "after data"


def test_unknown_when_a_time_is_missing():
    s = _planned()
    s.protocol.add_question(s.compare("y", by="group", title="Q"))
    _add_units(s)
    _add_y(s)
    s._values.first_added_at.pop("y")  # as read from a format-1 file
    r = s.protocol.questions["Q"].test("welch")
    assert r.timing["timing"] == "unknown"
    assert r.to_markdown().endswith("when the data arrived is unknown.")


def test_timing_is_kept_by_corrections_and_saves(tmp_path):
    s = _planned()
    s.protocol.add_question(s.compare("y", by="group", title="Q"))
    _add_units(s)
    _add_y(s)
    r = s.protocol.questions["Q"].test("welch")
    assert r.correct("bonferroni").timing == r.timing
    assert syn.correct([r])[0].timing == r.timing
    loaded = syn.load_result(r.save(tmp_path / "r.synr"))
    assert loaded.timing == r.timing
    assert loaded.to_dict()["timing"]["timing"] == "before data"


def test_results_saved_before_timing_load_with_none(tmp_path):
    import json
    import zipfile

    r = datasets.crossover(n_subjects=6).compare("score", by="condition").test("wilcoxon")
    path = r.save(tmp_path / "r.synr")
    with zipfile.ZipFile(path) as zf:
        members = {n: zf.read(n) for n in zf.namelist()}
    meta = json.loads(members["result.json"])
    meta.pop("timing")
    members["result.json"] = json.dumps(meta).encode()
    with zipfile.ZipFile(path, "w") as zf:
        for n, data in members.items():
            zf.writestr(n, data)
    loaded = syn.load_result(path)
    assert loaded.timing is None
    assert "Pre-specified" not in loaded.to_markdown() and "Not pre-specified" not in loaded.to_markdown()


def test_timing_values():
    assert TIMINGS == ("before data", "after data", "not pre-specified", "unknown")
    q = datasets.case_control(n_per_group=5).compare("score", by="group")
    assert timing(q)["timing"] in TIMINGS
