import json

import numpy as np
import pandas as pd
import pytest

import synaptome as syn
from synaptome.study import Dim, Variable

# -- Definitions ----------------------------------------------------------------------


def test_minimal_definition_and_str():
    v = Variable("weight", level="subject", dims=["time"], unit="kg")
    assert v.dtype == "float"
    assert v.dims == (Dim("time"),)
    assert v.dim_names == ("time",)
    assert not v.is_scalar
    assert str(v) == "weight[time]: float (kg) @ subject"


def test_dims_accept_name_dict_dim_or_single():
    v = Variable("erp", level="trial", dims=[{"name": "time", "unit": "ms"}, Dim("channel")])
    assert v.dims[0].unit == "ms"
    assert Variable("x", level="s", dims="time").dim_names == ("time",)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"name": "2x"}, "Invalid variable name"),
        ({"name": "value"}, "reserved"),
        ({"dtype": "complex"}, "Unknown dtype"),
        ({"scale": "loud"}, "Unknown scale"),
        ({"kind": "guessed"}, "Unknown kind"),
        ({"origin": "cooked"}, "Unknown origin"),
        ({"dims": ["t", "t"]}, "duplicate dimensions"),
        ({"dims": ["subject"]}, "can't share its name"),
        ({"dtype": "category", "scale": "ratio"}, "doesn't suit"),
        ({"dtype": "float", "categories": ("a",)}, "only apply"),
        ({"dtype": "int", "categories": (1, 1)}, "unique"),
        ({"dtype": "category", "range": (0, 1)}, "only applies"),
        ({"range": (5, 1)}, "above maximum"),
        ({"range": (1, 2, 3)}, "pair"),
        ({"level": ""}, "needs a `level`"),
    ],
)
def test_invalid_definitions(kwargs, match):
    base = {"name": "x", "level": "subject"}
    with pytest.raises(ValueError, match=match):
        Variable(**{**base, **kwargs})


def test_provenance_must_be_json_serializable():
    with pytest.raises(TypeError):
        Variable("x", level="s", provenance={"f": object()})
    with pytest.raises(TypeError, match="dict"):
        Variable("x", level="s", provenance=["pipeline"])


def test_round_trip_through_json():
    v = Variable(
        "onset",
        level="session",
        dtype="datetime",
        range=("2026-01-01", None),
        dims=[Dim("visit", description="planned visit")],
        description="Session start",
        kind="measured",
        origin="raw",
        provenance={"source": "CRF", "version": 2},
    )
    restored = Variable.from_dict(json.loads(json.dumps(v.to_dict())))
    assert restored == v
    assert restored.range[0] == pd.Timestamp("2026-01-01")


# -- Validation ---------------------------------------------------------------------------


def test_float_validation():
    v = Variable("w", level="s", range=(0, 10))
    out = v.validate([1, 2.5, None, np.nan])
    assert out.dtype == np.float64
    assert out.isna().sum() == 2
    with pytest.raises(TypeError, match="strings"):
        v.validate(["1.5"])
    with pytest.raises(TypeError, match="booleans"):
        v.validate([True])
    with pytest.raises(ValueError, match=r"\[11\.0\] outside range \[0, 10\]"):
        v.validate([1, 11])


def test_int_validation():
    v = Variable("n", level="s", dtype="int", categories=(1, 2, 3))
    out = v.validate([1.0, 2, None])
    assert str(out.dtype) == "Int64"
    assert out.tolist()[:2] == [1, 2]
    with pytest.raises(TypeError, match="non-integer"):
        v.validate([1.5])
    with pytest.raises(ValueError, match="not in categories"):
        v.validate([4])


def test_bool_validation():
    v = Variable("flag", level="s", dtype="bool")
    assert str(v.validate([True, None, False]).dtype) == "boolean"
    with pytest.raises(TypeError, match="non-boolean"):
        v.validate([1, 0])


def test_category_validation_and_ordering():
    v = Variable("pain", level="s", dtype="category", scale="ordinal", categories=("low", "mid", "high"))
    out = v.validate(["mid", "low", None])
    assert out.cat.ordered
    assert list(out.cat.categories) == ["low", "mid", "high"]
    assert out.isna().sum() == 1
    with pytest.raises(ValueError, match="'severe'"):
        v.validate(["severe"])
    free = Variable("group", level="s", dtype="category")
    assert not free.validate(["B", "A"]).cat.ordered
    with pytest.raises(TypeError, match="mixed strings and integers"):
        free.validate(["A", 1])
    with pytest.raises(TypeError, match="strings or integers"):
        free.validate([1.5])


def test_string_and_datetime_validation():
    assert Variable("note", level="s", dtype="string").validate(["ok", None]).tolist() == ["ok", None]
    with pytest.raises(TypeError, match="non-string"):
        Variable("note", level="s", dtype="string").validate([1])
    d = Variable("when", level="s", dtype="datetime", range=("2026-01-01", "2026-12-31"))
    assert d.validate(["2026-03-01"]).iloc[0] == pd.Timestamp("2026-03-01")
    with pytest.raises(TypeError, match="dates"):
        d.validate([20260301])
    with pytest.raises(ValueError, match="outside range"):
        d.validate(["2027-01-01"])


def test_check_dims():
    v = Variable("erp", level="trial", dims=["time", "channel"])
    v.check_dims(["channel", "time"])
    with pytest.raises(ValueError, match=r"missing dimension\(s\) \['channel'\]"):
        v.check_dims(["time"])
    with pytest.raises(ValueError, match=r"unexpected dimension\(s\) \['freq'\]"):
        v.check_dims(["time", "channel", "freq"])


# -- Inference ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "dtype", "scale"),
    [
        ([1.5, 2.0], "float", None),
        ([1, 2], "int", None),
        ([1, 2, None], "float", None),  # pandas makes this float64; not guessed back to int
        (pd.Series([1, None], dtype="Int64"), "int", None),
        (pd.Series([1, 2], dtype="int32"), "int", None),
        ([True, False], "bool", "nominal"),
        (["A", "B", None], "category", "nominal"),
        (pd.Categorical(["x", "y"]), "category", "nominal"),
        (pd.to_datetime(["2026-01-01"]), "datetime", "interval"),
        ([None, None], "float", None),
        ([1, 2.5], "float", None),
    ],
)
def test_infer(values, dtype, scale):
    v = Variable.infer("x", values, level="subject")
    assert (v.dtype, v.scale, v.inferred) == (dtype, scale, True)


def test_infer_rejects_mixed_types():
    with pytest.raises(TypeError, match="mixed value types"):
        Variable.infer("x", ["a", 1], level="s")


def test_inferred_definition_validates_its_own_data():
    data = ["A", "B", "A"]
    assert Variable.infer("group", data, level="s").validate(data).tolist() == data


# -- Dictionary ----------------------------------------------------------------------------------


@pytest.fixture
def study():
    s = syn.Study()
    s.units.define("subject > trial")
    return s


def test_define_update_remove(study):
    study.variables.define("age", level="subject", dtype="int", unit="years")
    assert "age" in study.variables
    assert study.variables.names == ["age"]
    updated = study.variables.update("age", description="Age at inclusion", range=(18, 99))
    assert updated.range == (18, 99)
    with pytest.raises(ValueError, match="already defined"):
        study.variables.define("age", level="subject")
    with pytest.raises(TypeError, match="Unknown Variable field"):
        study.variables.update("age", colour="red")
    study.variables.remove("age")
    assert len(study.variables) == 0
    with pytest.raises(KeyError, match="Unknown variable"):
        study.variables["age"]


def test_update_clears_inferred_flag(study):
    study.variables.add(Variable.infer("group", ["A"], level="subject"))
    assert not study.variables.update("group", description="arm").inferred


def test_dictionary_checks_against_hierarchy(study):
    with pytest.raises(KeyError, match="unknown level 'session'"):
        study.variables.define("x", level="session")
    with pytest.raises(ValueError, match="already a level name"):
        study.variables.define("trial", level="subject")
    with pytest.raises(ValueError, match="are level names"):
        study.variables.define("x", level="subject", dims=["trial"])
    study.variables.define("weight", level="subject", dims=["time"])
    with pytest.raises(ValueError, match="already a dimension"):
        study.variables.define("time", level="subject")
    with pytest.raises(ValueError, match="are variable names"):
        study.variables.define("rt", level="trial", dims=["weight"])


def test_new_levels_cannot_reuse_variable_or_dimension_names(study):
    study.variables.define("weight", level="subject", dims=["time"])
    with pytest.raises(ValueError, match="already a variable name"):
        study.units.define("weight")
    with pytest.raises(ValueError, match="already a dimension name"):
        study.units.define("subject > time")


def test_to_frame_and_list_round_trip(study):
    study.variables.define("weight", level="subject", dims=["time"], unit="kg", scale="ratio")
    study.variables.define("rt", level="trial", unit="ms")
    frame = study.variables.to_frame()
    assert frame["name"].tolist() == ["weight", "rt"]
    assert frame.loc[0, "dims"] == "time"

    other = syn.Study()
    other.units.define("subject > trial")
    other.variables.load_list(json.loads(json.dumps(study.variables.to_list())))
    assert [other.variables[n] for n in other.variables] == [study.variables[n] for n in study.variables]


def test_repr(study):
    assert repr(study.variables) == "VariableDictionary(empty)"
    study.variables.define("rt", level="trial", unit="ms")
    assert repr(study.variables) == "VariableDictionary\n  rt: float (ms) @ trial"
