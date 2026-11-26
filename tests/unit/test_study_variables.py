import json

import numpy as np
import pandas as pd
import pytest

import synaptome as syn
from synaptome.study import Dim, Variable

# -- Definitions ----------------------------------------------------------------------


def test_minimal_definition_and_str():
    v = Variable("weight", level="subject", dims=["time"], measurement_unit="kg")
    assert v.dtype == "float"
    assert v.dims == (Dim("time"),)
    assert v.dim_names == ("time",)
    assert not v.is_scalar
    assert str(v) == "weight[time]: float (kg) @ subject"


def test_dims_accept_name_dict_dim_or_single():
    v = Variable("erp", level="trial", dims=[{"name": "time", "measurement_unit": "ms"}, Dim("channel")])
    assert v.dims[0].measurement_unit == "ms"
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


def test_legacy_unit_key_is_read_as_measurement_unit():
    # definitions saved before the rename used the key `unit`
    old = {"name": "rt", "level": "trial", "unit": "ms", "dims": [{"name": "time", "unit": "s"}]}
    v = Variable.from_dict(old)
    assert v.measurement_unit == "ms"
    assert v.dims[0].measurement_unit == "s"
    assert "unit" not in v.to_dict()
    with pytest.raises(ValueError, match="Give `measurement_unit` only"):
        Variable.from_dict({**old, "measurement_unit": "s"})


def test_unit_keyword_points_to_measurement_unit(study):
    with pytest.raises(TypeError, match=r"Unknown Variable field\(s\) \['unit'\]\. The measurement unit"):
        study.variables.define("rt", level="trial", unit="ms")
    study.variables.define("rt", level="trial", measurement_unit="ms")
    with pytest.raises(TypeError, match="The measurement unit is `measurement_unit`"):
        study.variables.update("rt", unit="s")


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
    study.variables.define("age", level="subject", dtype="int", measurement_unit="years")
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
    study.variables.define("weight", level="subject", dims=["time"], measurement_unit="kg", scale="ratio")
    study.variables.define("rt", level="trial", measurement_unit="ms")
    frame = study.variables.to_frame()
    assert frame["name"].tolist() == ["weight", "rt"]
    assert frame.loc[0, "dims"] == "time"

    other = syn.Study()
    other.units.define("subject > trial")
    other.variables.load_list(json.loads(json.dumps(study.variables.to_list())))
    assert [other.variables[n] for n in other.variables] == [study.variables[n] for n in study.variables]


def test_repr(study):
    assert repr(study.variables) == "VariableDictionary(empty)"
    study.variables.define("rt", level="trial", measurement_unit="ms")
    assert repr(study.variables) == "VariableDictionary\n  rt: float (ms) @ trial"


# -- Replicate variables ----------------------------------------------------------------


def test_dim_kind():
    assert Dim("draw", kind="replicate").kind == "replicate"
    assert Dim.coerce({"name": "time", "measurement_unit": "s"}).kind is None  # files written before `kind`
    with pytest.raises(ValueError, match="Unknown dimension kind 'bootstrap'"):
        Dim("draw", kind="bootstrap")


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"dims": [Dim("draw", kind="replicate")]}, "replicate dimension.*no `replicates_of`"),
        ({"replicates_of": "acc"}, "exactly one dimension of kind"),
        (
            {"replicates_of": "acc", "dims": [Dim("b", kind="replicate"), Dim("j", kind="jackknife")]},
            "exactly one dimension of kind",
        ),
        ({"replicates_of": "acc_boot", "dims": [Dim("draw", kind="replicate")]}, "can't replicate itself"),
        (
            {"replicates_of": "acc", "dims": [Dim("draw", kind="replicate")], "dtype": "category"},
            "dtype must be float or int",
        ),
    ],
)
def test_invalid_replicate_definitions(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Variable(name="acc_boot", level="run", **kwargs)


@pytest.fixture
def benchmark():
    s = syn.Study()
    s.units.define("region > run")
    s.variables.define("accuracy", level="run", dims=["method"])
    return s


def test_replicate_variable(benchmark):
    boot = benchmark.variables.define(
        "accuracy_boot", level="run", dims=["method", Dim("draw", kind="replicate")], replicates_of="accuracy"
    )
    assert boot.replicate_dim.name == "draw"
    assert benchmark.variables["accuracy"].replicate_dim is None
    assert benchmark.variables.replicates("accuracy") == [boot]
    jack = benchmark.variables.define(
        "accuracy_jack",
        level="run",
        dims=[Dim("left_out", kind="jackknife"), "method"],
        replicates_of="accuracy",
    )
    assert jack.replicate_dim.kind == "jackknife"
    links = benchmark.variables.to_frame().set_index("name")["replicates_of"]
    assert pd.isna(links["accuracy"])  # None with pandas 2, NaN with pandas 3's string dtype
    assert links[["accuracy_boot", "accuracy_jack"]].tolist() == ["accuracy", "accuracy"]


DRAW = Dim("draw", kind="replicate")


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"replicates_of": "precision"}, KeyError, "unknown variable 'precision'. Define 'precision' first"),
        ({"level": "region"}, ValueError, "at level 'region', but .* 'accuracy', is at level 'run'"),
        ({"dims": [DRAW]}, ValueError, r"missing \['method'\], unexpected \[\]"),
        ({"dims": ["method", "snr", DRAW]}, ValueError, r"missing \[\], unexpected \['snr'\]"),
    ],
)
def test_replicate_must_fit_its_variable(benchmark, kwargs, error, match):
    fields = {"level": "run", "dims": ["method", DRAW], "replicates_of": "accuracy", **kwargs}
    with pytest.raises(error, match=match):
        benchmark.variables.define("accuracy_boot", **fields)


def test_no_replicate_of_a_replicate(benchmark):
    benchmark.variables.define(
        "accuracy_boot", level="run", dims=["method", Dim("draw", kind="replicate")], replicates_of="accuracy"
    )
    with pytest.raises(ValueError, match="itself a replicate of 'accuracy'"):
        benchmark.variables.define(
            "boot_boot",
            level="run",
            dims=["method", Dim("draw", kind="replicate")],
            replicates_of="accuracy_boot",
        )


def test_replicated_variable_is_protected(benchmark):
    benchmark.variables.define(
        "accuracy_boot", level="run", dims=["method", Dim("draw", kind="replicate")], replicates_of="accuracy"
    )
    with pytest.raises(ValueError, match=r"Can't remove 'accuracy': \['accuracy_boot'\] replicate it"):
        benchmark.variables.remove("accuracy")
    with pytest.raises(ValueError, match=r"dimensions of 'accuracy' plus 'draw'"):
        benchmark.variables.update("accuracy", dims=["method", "snr"])
    with pytest.raises(ValueError, match="is at level 'run', but"):
        benchmark.variables.update("accuracy", level="region")
    benchmark.variables.update("accuracy", measurement_unit="%")  # other fields are free
    benchmark.variables.remove("accuracy_boot")
    benchmark.variables.remove("accuracy")


def test_replicate_round_trip_through_json(benchmark):
    benchmark.variables.define(
        "accuracy_boot", level="run", dims=["method", Dim("draw", kind="replicate")], replicates_of="accuracy"
    )
    data = json.loads(json.dumps(benchmark.variables.to_list()))
    assert data[1]["dims"][1]["kind"] == "replicate"
    assert [Variable.from_dict(d) for d in data] == [benchmark.variables[n] for n in benchmark.variables]
    old = {k: v for k, v in data[0].items() if k != "replicates_of"}  # written before `replicates_of`
    assert Variable.from_dict(old) == benchmark.variables["accuracy"]


# -- Dimension scales -------------------------------------------------------------------------


def test_dim_scale_default_and_declared():
    assert Dim("time").scale is None
    assert Dim("time").effective_scale(pd.Series([0, 1])) == "interval"
    assert Dim("cond").effective_scale(pd.Series(["u", "v"])) == "nominal"
    assert Dim("flag").effective_scale(pd.Series([True, False])) == "nominal"
    assert Dim("time").effective_scale() == "nominal"
    assert Dim("channel", scale="nominal").effective_scale(pd.Series([1, 2])) == "nominal"
    assert Dim.coerce({"name": "visit", "scale": "ordinal"}).scale == "ordinal"
    with pytest.raises(ValueError, match="Unknown dimension scale 'ordered'"):
        Dim("visit", scale="ordered")


def test_ordered_dimension_needs_numeric_coordinates(study):
    study.variables.define("x", level="subject", dims=[Dim("visit", scale="ordinal")])
    frame = pd.DataFrame({"subject": ["a", "a"], "visit": ["baseline", "w4"], "x": [1.0, 2.0]})
    with pytest.raises(ValueError, match=r"Dimension 'visit' of 'x' is declared ordinal.*not supported yet"):
        study.add("x", frame)
    study.add("x", frame.assign(visit=[1, 2]))
    assert study.n_values("x") == 2


def test_scale_change_checked_against_stored_coordinates(study):
    study.variables.define("y", level="subject", dims=["cond"])
    study.add("y", pd.DataFrame({"subject": ["a", "a"], "cond": ["u", "v"], "y": [1.0, 2.0]}))
    with pytest.raises(ValueError, match=r"'cond' of 'y' is declared interval"):
        study.variables.update("y", dims=[Dim("cond", scale="interval")])
    study.variables.update("y", dims=[Dim("cond", scale="nominal", description="Condition")])
    assert study.variables["y"].dims[0].description == "Condition"


def test_dim_scale_round_trip_through_json():
    v = Variable("erp", level="trial", dims=[Dim("time", scale="interval"), Dim("channel", scale="nominal")])
    assert Variable.from_dict(json.loads(json.dumps(v.to_dict()))) == v
    old = {"name": "erp", "level": "trial", "dims": [{"name": "time", "unit": "ms"}]}
    assert Variable.from_dict(old).dims[0].scale is None  # files written before dimension scales
