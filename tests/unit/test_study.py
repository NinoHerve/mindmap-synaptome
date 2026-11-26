import pandas as pd
import pytest

import synaptome as syn


def test_study_holds_info_protocol_and_units():
    study = syn.Study("Weight trial", status="ongoing", license="CC-BY-4.0")
    assert study.title == "Weight trial"
    assert study.info.license == "CC-BY-4.0"
    study.protocol.update(arms=["placebo", "drug"])
    assert [a.name for a in study.protocol.arms] == ["placebo", "drug"]
    study.units.define("subject")
    study.units.add_units("subject", ["s1", "s2"])
    assert repr(study) == "Study('Weight trial', ongoing; levels: subject(2); variables: 0)"


def test_empty_study_repr():
    assert repr(syn.Study()) == "Study('Untitled study'; levels: none; variables: 0)"


@pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")
def test_concat_keeps_the_earliest_first_added_time():
    a = syn.Study()
    a.add("x", pd.DataFrame({"subject": ["s1"], "x": [1.0]}), level="subject")
    b = syn.Study()
    b.add("x", pd.DataFrame({"subject": ["s2"], "x": [2.0]}), level="subject")
    both = syn.concat([b, a])
    assert both.first_added_at("x") == a.first_added_at("x") < b.first_added_at("x")
    b._values.first_added_at.pop("x")  # e.g. read from a format-1 file
    assert syn.concat([a, b]).first_added_at("x") is None  # unknown stays unknown
