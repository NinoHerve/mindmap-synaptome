import pandas as pd
import pytest

import synaptome as syn
from synaptome.questions import data_key
from synaptome.questions.fingerprint import definition_fingerprint
from synaptome.study import Dim


def build(order=None, extra=False):
    s = syn.Study()
    s.units.define("subject")
    s.variables.define("group", level="subject", dtype="category", categories=("a", "b"), scale="nominal")
    s.variables.define("score", level="subject", dims=[Dim("time")], scale="interval", range=(0, 100))
    subjects = pd.DataFrame({"subject": ["s1", "s2", "s3", "s4"], "group": ["a", "a", "b", "b"]})
    values = pd.DataFrame(
        {
            "subject": ["s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4"],
            "time": [0, 1] * 4,
            "score": [10.0, 11.0, 12.0, 14.0, 20.0, 21.0, 22.0, 25.0],
        }
    )
    if order is not None:
        subjects, values = subjects.iloc[order[0]], values.iloc[order[1]]
    s.add_units("subject", subjects)
    s.add("score", values)
    if extra:
        s.variables.define("other", level="subject", scale="ratio")
        s.add("other", pd.DataFrame({"subject": ["s1"], "other": [1.0]}))
    return s


def key(study):
    return study.compare("score", by="group", reduce={"time": "mean"}).data_key


def test_stable_and_formatted():
    k = key(build())
    assert k == key(build())
    assert k.startswith("v1:") and len(k) == 3 + 64


def test_unchanged_by_row_order_unrelated_variables_and_documentation():
    base = key(build())
    assert key(build(order=([3, 1, 0, 2], [7, 2, 5, 0, 1, 6, 4, 3]))) == base
    assert key(build(extra=True)) == base
    study = build()
    study.variables.update("score", description="A score", provenance={"pipeline": "x"})
    assert key(study) == base


def test_changed_by_values_read():
    base = key(build())
    study = build()
    study.add("score", pd.DataFrame({"subject": ["s1"], "time": [0], "score": [99.0]}), overwrite=True)
    assert key(study) != base
    assert key(build().select(units={"subject": ["s1", "s2", "s3"]})) != base


@pytest.mark.parametrize(
    "change",
    [
        {"range": (0, 200)},
        {"scale": "ratio"},
        {"measurement_unit": "points"},
        {"dims": [Dim("time", scale="ordinal")]},
    ],
)
def test_changed_by_definitions_read(change):
    study = build()
    study.variables.update("score", **change)
    assert key(study) != key(build())


def test_changed_by_the_factor_definition():
    study = build()
    study.variables.update("group", categories=("a", "b", "c"))
    assert key(study) != key(build())


def test_definition_fingerprint_fields():
    var = build().variables["score"]
    fp = definition_fingerprint(var)
    assert "description" not in fp and "provenance" not in fp and "inferred" not in fp
    assert fp["dims"] == [{"name": "time", "measurement_unit": None, "kind": None, "scale": None}]


def test_direct_call_and_categorical_columns():
    var = build().variables["score"]
    table = pd.DataFrame({"g": pd.Categorical(["x", "y"]), "v": [1.0, 2.0]})
    plain = table.assign(g=table["g"].astype(object))
    assert data_key(table, [var]) == data_key(plain, [var])
    assert data_key(table, [var]) != data_key(table.rename(columns={"v": "w"}), [var])
