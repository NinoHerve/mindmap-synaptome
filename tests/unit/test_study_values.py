import numpy as np
import pandas as pd
import pytest

import synaptome as syn

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")

SUBJECTS = pd.DataFrame(
    {"subject": ["s1", "s2", "s3", "s4"], "group": ["A", "A", "B", "B"], "age": [30, 41, 25, 50]}
)


def weights(subjects=("s1", "s2", "s3", "s4"), times=(0, 4, 8)):
    n = len(subjects) * len(times)
    return pd.DataFrame(
        {
            "subject": np.repeat(subjects, len(times)),
            "time": np.tile(times, len(subjects)),
            "weight": 70.0 + np.arange(n),
        }
    )


@pytest.fixture
def study():
    s = syn.Study("Trial")
    s.add_units("subject", SUBJECTS)
    s.add("weight", weights())
    return s


# -- add_units ----------------------------------------------------------------------------


def test_add_units_creates_level_and_attribute_variables(study):
    assert study.units.n_units("subject") == 4
    assert study.variables["group"].dtype == "category"
    assert study.variables["age"].dtype == "int"
    assert study.variables["age"].level == "subject"


def test_add_units_emits_one_combined_notice():
    s = syn.Study()
    with pytest.warns(syn.InferenceNotice, match="subject variables") as record:
        s.add_units("subject", SUBJECTS)
    notices = [w for w in record if issubclass(w.category, syn.InferenceNotice)]
    assert len(notices) == 1
    assert notices[0].message.variables == ("group", "age")


def test_add_units_rejects_unrelated_level_columns(study):
    study.units.define("stimulus")
    with pytest.raises(ValueError, match=r"\['stimulus'\] are levels"):
        study.add_units("subject", pd.DataFrame({"subject": ["s9"], "stimulus": ["x"]}))
    assert study.units.n_units("subject") == 4  # nothing was added


def test_add_units_with_plain_ids():
    s = syn.Study()
    assert s.add_units("subject", ["a", "b"]) == 2
    assert len(s.variables) == 0


# -- add: long tables --------------------------------------------------------------------------


def test_add_infers_definition_and_notifies():
    s = syn.Study()
    s.add_units("subject", ["s1", "s2"])
    with pytest.warns(syn.InferenceNotice, match=r"weight\[time\]: float @ subject") as record:
        var = s.add("weight", weights(("s1", "s2")))
    assert record[0].message.variables == ("weight",)
    assert var.dims[0].name == "time"
    assert var.inferred


def test_add_needs_level_when_none_is_recognized():
    s = syn.Study()
    with pytest.raises(ValueError, match="Which column identifies the units"):
        s.add("weight", weights())
    s.add("weight", weights(), level="subject")  # creates the level and its units
    assert s.units.n_units("subject") == 4


def test_add_deepest_level_is_inferred():
    s = syn.Study()
    s.units.define("subject > session")
    df = pd.DataFrame({"subject": ["s1", "s1"], "session": [1, 2], "bp": [120.0, 118.0]})
    assert s.add("bp", df).level == "session"
    assert s.units.n_units("subject") == 1  # created with the first data


def test_add_unrelated_levels_is_ambiguous():
    s = syn.Study()
    s.units.define("subject")
    s.units.define("stimulus")
    df = pd.DataFrame({"subject": ["s1"], "stimulus": ["x"], "rating": [3.0]})
    with pytest.raises(ValueError, match="unrelated levels"):
        s.add("rating", df)


def test_explicit_dims_and_value_column():
    s = syn.Study()
    df = pd.DataFrame({"subject": ["s1", "s1"], "t": [0, 1], "w": [1.0, 2.0]})
    var = s.add("weight", df, level="subject", value="w", dims=["t"])
    assert var.dim_names == ("t",)
    with pytest.raises(ValueError, match="No column 'weight'"):
        s.add("weight", df.drop(columns="w"), overwrite=True)
    with pytest.raises(ValueError, match="unexpected"):
        s.add("other", df.assign(extra=1), level="subject", value="w", dims=["t"])


def test_strict_validation_once_defined(study):
    with pytest.raises(TypeError, match="strings"):
        study.add("weight", weights().assign(weight="heavy"), overwrite=True)
    with pytest.raises(ValueError, match="missing dimension"):
        study.add("weight", weights().drop(columns="time"), overwrite=True)
    with pytest.raises(ValueError, match="unexpected dimension"):
        study.add("weight", weights().assign(visit=1), overwrite=True)
    with pytest.raises(ValueError, match="defined at level 'subject'"):
        study.add("weight", weights(), level="site")
    with pytest.raises(ValueError, match="missing coordinates"):
        study.add("weight", weights().assign(time=np.nan), overwrite=True)


def test_unknown_units_after_first_data(study):
    new = pd.DataFrame({"subject": ["s9"], "time": [0], "weight": [80.0]})
    with pytest.raises(KeyError, match="unknown subject units"):
        study.add("weight", new)
    study.add("weight", new, create_units=True)
    assert study.units.n_units("subject") == 5


def test_duplicates_and_overwrite(study):
    with pytest.raises(ValueError, match="already stored"):
        study.add("weight", weights())
    dup = pd.concat([weights(("s1",), (0,))] * 2)
    with pytest.raises(ValueError, match=r"same address twice, e.g. \{'subject': 's1', 'time': 0\}"):
        study.add("weight", dup, overwrite=True)
    study.add("weight", weights(("s1",), (0,)).assign(weight=99.0), overwrite=True)
    df = study.to_df("weight")
    assert df.loc[(df.subject == "s1") & (df.time == 0), "weight"].item() == 99.0
    assert len(df) == 12


def test_failed_add_leaves_study_unchanged():
    s = syn.Study()
    s.units.define("subject")
    s.add("label", pd.DataFrame({"subject": ["s1"], "label": ["a"]}))
    with pytest.raises(ValueError, match=r"same address twice, e.g. \{'subject': 's9'\}"):
        s.add("dup", pd.DataFrame({"subject": ["s9", "s9"], "dup": [1.0, 2.0]}), create_units=True)
    assert "dup" not in s.variables
    assert s.units.n_units("subject") == 1  # s9 creation rolled back


def test_added_at_and_n_values(study):
    assert study.n_values("weight") == 12
    first = study.added_at("weight")
    assert study.first_added_at("weight") == first
    study.add("weight", weights(("s1",), (12,)))
    assert study.added_at("weight") > first
    assert study.first_added_at("weight") == first  # the first values don't move


def test_first_added_at_through_overwrite_rename_and_removal(study):
    first = study.first_added_at("weight")
    study.add("weight", weights(("s1",), (0,)), overwrite=True)
    assert study.first_added_at("weight") == first
    study = study.rename(variables={"weight": "mass"})
    assert study.first_added_at("mass") == first
    copy = study.copy()
    assert copy.first_added_at("mass") == first
    assert study.select(variables="mass").first_added_at("mass") == first
    study.variables.define("later", level="subject")
    assert study.first_added_at("later") is None
    study.variables.remove("mass")
    assert "mass" not in study._values.first_added_at


# -- add: arrays for one unit ------------------------------------------------------------------------


def test_array_input_with_coordinates(study):
    study.units.define("subject > trial")
    arr = np.arange(6.0).reshape(3, 2)
    var = study.add("erp", arr, subject="s1", trial=1, time=[0, 1, 2], channel=["a", "b"])
    assert var.dim_names == ("time", "channel")
    df = study.to_df("erp")
    assert df.shape == (6, 5)
    assert df.loc[(df.time == 2) & (df.channel == "b"), "erp"].item() == 5.0


def test_scalar_array_input(study):
    study.add("height", 1.80, subject="s1")
    assert study.to_df("height")["height"].tolist() == [1.80]


def test_first_array_in_empty_study_names_the_level():
    s = syn.Study()
    s.add("age", 34, subject="s1")
    assert "subject" in s.units
    assert s.units.n_units("subject") == 1


def test_array_input_errors(study):
    with pytest.raises(ValueError, match="2 axes but 1 coordinate"):
        study.add("x", np.zeros((2, 2)), subject="s1", time=[0, 1])
    with pytest.raises(ValueError, match="length 3"):
        study.add("x", np.zeros(2), subject="s1", time=[0, 1, 2])
    with pytest.raises(ValueError, match="neither known levels"):
        study.add("x", 1.0, subject="s1", visit=2)
    with pytest.raises(TypeError, match="array input"):
        study.add("x", weights(), subject="s1")


# -- definitions and stored values -------------------------------------------------------------------


def test_changing_definitions_is_checked_against_values(study):
    study.variables.update("weight", range=(0, 500), measurement_unit="kg")
    with pytest.raises(ValueError, match="outside range"):
        study.variables.update("weight", range=(0, 75))
    with pytest.raises(ValueError, match="dimensions"):
        study.variables.update("weight", dims=())
    study.units.define("subject > session")
    with pytest.raises(ValueError, match="already has values"):
        study.variables.update("weight", level="session")


def test_removing_a_definition_removes_its_values(study):
    study.variables.remove("weight")
    study.add("weight", weights().assign(weight=1.0))  # re-inferred, no duplicates left behind
    assert study.n_values("weight") == 12


# -- views ---------------------------------------------------------------------------------------------


def test_to_df_with_ancestor_variables():
    s = syn.Study()
    s.units.define("site > subject > session")
    s.add_units("site", pd.DataFrame({"site": ["A", "B"], "country": ["CH", "FR"]}))
    s.add_units("subject", pd.DataFrame({"site": ["A", "B"], "subject": ["s1", "s1"], "sex": ["F", "M"]}))
    s.add(
        "bp", pd.DataFrame({"site": ["A", "B"], "subject": ["s1", "s1"], "session": [1, 1], "bp": [120, 130]})
    )
    df = s.to_df("bp", with_=True)
    assert df.columns.tolist() == ["site", "subject", "session", "bp", "country", "sex"]
    assert df.set_index("site").loc["B", "sex"] == "M"


def test_to_df_with_same_dims(study):
    study.add("fat", weights().rename(columns={"weight": "fat"}).assign(fat=0.2))
    df = study.to_df("weight", with_=["fat"])
    assert (df["fat"] == 0.2).all()
    with pytest.raises(ValueError, match="doesn't have"):
        study.to_df("group", with_=["weight"])


def test_to_df_rejects_lower_levels(study):
    study.units.define("subject > trial")
    study.add("rt", pd.DataFrame({"subject": ["s1"], "trial": [1], "rt": [0.3]}))
    with pytest.raises(ValueError, match="isn't 'subject' or above"):
        study.to_df("weight", with_=["rt"])


def test_category_values_come_back_as_categorical(study):
    group = study.to_df("group")["group"]
    assert isinstance(group.dtype, pd.CategoricalDtype)
    assert list(group.cat.categories) == ["A", "B"]


def test_defined_variable_without_values(study):
    study.variables.define("score", level="subject", dims=["item"])
    df = study.to_df("score")
    assert df.columns.tolist() == ["subject", "item", "score"]
    assert df.empty


def test_table(study):
    table = study.table("subject")
    assert table.columns.tolist() == ["subject", "group", "age"]
    assert len(table) == 4
    with pytest.raises(ValueError, match="use to_df"):
        study.table("subject", ["weight"])


def test_describe(study):
    d = study.describe().set_index("variable")
    assert d.loc["weight", "dims"] == "time(3)"
    assert d.loc["weight", "values"] == 12
    assert d.loc["age", "units_with_values"] == 4
    assert bool(d.loc["age", "inferred"])


# -- select / drop / rename / copy / concat -------------------------------------------------------------


def test_copy_is_independent(study):
    other = study.copy()
    other.add("weight", weights(("s1",), (12,)))
    other.units.define("subject > trial")
    assert study.n_values("weight") == 12
    assert "trial" not in study.units
    with pytest.raises(ValueError, match="already a variable name"):
        other.units.define("weight")  # hooks re-wired to the copy


def test_select_variables(study):
    small = study.select(variables="weight")
    assert small.variables.names == ["weight"]
    assert study.variables.names == ["group", "age", "weight"]


def test_select_and_drop_units(study):
    kept = study.select(units={"subject": ["s1", "s3"]})
    assert kept.table("subject")["subject"].tolist() == ["s1", "s3"]
    assert kept.n_values("weight") == 6
    dropped = study.drop(units={"subject": "s1"})
    assert dropped.units.n_units("subject") == 3
    with pytest.raises(KeyError, match="Unknown subject"):
        study.select(units={"subject": ["s9"]})


def test_select_where_and_cascade_to_children(study):
    study.units.define("subject > trial")
    study.add("rt", pd.DataFrame({"subject": ["s1", "s3"], "trial": [1, 1], "rt": [0.3, 0.4]}))
    group_a = study.select(where={"group": "A"})
    assert set(group_a.to_df("weight")["subject"]) == {"s1", "s2"}
    assert group_a.to_df("rt")["subject"].tolist() == ["s1"]
    assert group_a.units.n_units("trial") == 1
    not_a = study.drop(where={"group": "A"})
    assert set(not_a.table("subject")["subject"]) == {"s3", "s4"}
    with pytest.raises(ValueError, match="scalar variable"):
        study.select(where={"weight": 70.0})


def test_select_and_drop_coordinates(study):
    early = study.select(coords={"time": slice(None, 4)})
    assert sorted(early.to_df("weight")["time"].unique()) == [0, 4]
    assert study.select(coords={"time": 8}).n_values("weight") == 4
    assert study.drop(coords={"time": [0, 8]}).n_values("weight") == 4
    with pytest.raises(KeyError, match="No variable has a dimension"):
        study.select(coords={"freq": [1]})
    with pytest.raises(ValueError, match="step"):
        study.select(coords={"time": slice(0, 8, 2)})


def test_rename(study):
    renamed = study.rename(variables={"weight": "mass"}, dims={"time": "week"})
    assert renamed.variables["mass"].dim_names == ("week",)
    assert renamed.to_df("mass").columns.tolist() == ["subject", "week", "mass"]
    assert renamed.variables.names == ["group", "age", "mass"]
    assert "weight" in study.variables
    with pytest.raises(ValueError, match="already exists"):
        study.rename(variables={"weight": "age"})
    with pytest.raises(ValueError, match="taken"):
        study.rename(dims={"time": "subject"})


def test_concat(study):
    part1 = study.select(units={"subject": ["s1", "s2"]})
    part2 = study.select(units={"subject": ["s3", "s4"]})
    whole = syn.concat([part1, part2], title="Merged")
    assert whole.title == "Merged"
    pd.testing.assert_frame_equal(
        whole.to_df("weight").sort_values(["subject", "time"]).reset_index(drop=True),
        study.to_df("weight").sort_values(["subject", "time"]).reset_index(drop=True),
    )
    with pytest.raises(ValueError, match="already stored"):
        syn.concat([study, part1])


def test_concat_rejects_incompatible_definitions(study):
    other = study.copy()
    other.variables.update("weight", measurement_unit="lb")
    with pytest.raises(ValueError, match="defined differently"):
        syn.concat([study.select(units={"subject": "s1"}), other.select(units={"subject": "s2"})])


# -- Joins through the hierarchy ------------------------------------------------------------


@pytest.fixture
def crossed():
    """rt at trial < subject * stimulus; condition at stimulus, group at subject."""
    s = syn.Study()
    s.units.define("trial < subject * stimulus")
    s.add_units("subject", pd.DataFrame({"subject": ["a", "b"], "group": ["c", "t"]}))
    s.add_units("stimulus", pd.DataFrame({"stimulus": ["x", "y"], "condition": ["easy", "hard"]}))
    s.add(
        "rt",
        pd.DataFrame(
            {
                "subject": ["a", "a", "b"],
                "stimulus": ["x", "y", "x"],
                "trial": [1, 2, 1],
                "rt": [0.3, 0.5, 0.4],
            }
        ),
    )
    return s


def test_join_from_both_crossed_parents(crossed):
    df = crossed.to_df("rt", with_=["condition", "group"])
    assert df.columns.tolist() == ["subject", "stimulus", "trial", "rt", "condition", "group"]
    assert df["condition"].tolist() == ["easy", "hard", "easy"]
    assert df["group"].tolist() == ["c", "c", "t"]
    assert set(crossed.to_df("rt", with_=True).columns) >= {"condition", "group"}


def test_join_across_crossed_levels_raises(crossed):
    with pytest.raises(ValueError, match=r"each subject unit relates to several stimulus units\. Reduce"):
        crossed.to_df("group", with_=["condition"])
    with pytest.raises(ValueError, match="each subject unit relates to several trial units"):
        crossed.to_df("group", with_=["rt"])


def test_join_unrelated_levels_raises(crossed):
    crossed.add_units("site", pd.DataFrame({"site": ["p"], "country": ["FR"]}))
    with pytest.raises(ValueError, match="not related through the hierarchy"):
        crossed.to_df("rt", with_=["country"])
    with pytest.raises(ValueError, match="not related through the hierarchy"):
        crossed.table("subject", ["country"])


def test_join_through_a_diamond_is_one_to_one():
    # session < subject * scanner, both under site: two routes up to site, one site per session
    s = syn.Study()
    s.units.define("site > subject")
    s.units.define("site > scanner")
    s.units.define("session < subject * scanner")
    s.add_units("site", pd.DataFrame({"site": ["A"], "city": ["Lyon"]}))
    s.add(
        "snr", pd.DataFrame({"site": ["A"], "subject": [1], "scanner": ["m1"], "session": [1], "snr": [9.0]})
    )
    assert s.to_df("snr", with_=["city"])["city"].tolist() == ["Lyon"]


# -- Replicates through rename and select ------------------------------------------------


@pytest.fixture
def boot(study):
    study.variables.define(
        "weight_boot",
        level="subject",
        dims=["time", syn.study.Dim("draw", kind="replicate")],
        replicates_of="weight",
    )
    return study


def test_rename_keeps_replicates_linked(boot):
    renamed = boot.rename(variables={"weight": "mass"}, dims={"draw": "b"})
    assert renamed.variables["weight_boot"].replicates_of == "mass"
    assert renamed.variables["weight_boot"].replicate_dim == syn.study.Dim("b", kind="replicate")
    assert boot.variables["weight_boot"].replicates_of == "weight"


def test_select_keeps_replicates_with_their_variable(boot):
    with pytest.raises(ValueError, match=r"Can't remove 'weight': \['weight_boot'\] replicate it"):
        boot.select(variables=["weight_boot"])
    assert boot.select(variables=["weight", "weight_boot"]).variables.names == ["weight", "weight_boot"]
    assert boot.drop(variables=["weight_boot"]).variables.names == ["group", "age", "weight"]
