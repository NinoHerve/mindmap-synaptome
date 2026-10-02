import numpy as np
import pandas as pd
import pytest

from synaptome.study import UnitHierarchy


@pytest.fixture
def nested():
    units = UnitHierarchy()
    units.define("site > subject > session")
    return units


@pytest.fixture
def crossed():
    units = UnitHierarchy()
    units.define("trial < subject * stimulus")
    return units


# -- Levels -----------------------------------------------------------------------


def test_define_nesting(nested):
    assert [lvl.name for lvl in nested.levels] == ["site", "subject", "session"]
    assert nested.parents("session") == ("subject",)
    assert nested.ancestors("session") == ("site", "subject")
    assert nested.descendants("site") == ("subject", "session")
    assert nested.children("subject") == ("session",)
    assert nested.roots() == ("site",)
    assert nested.key_columns("session") == ["site", "subject", "session"]


@pytest.mark.parametrize("expression", ["trial < subject * stimulus", "subject * stimulus > trial"])
def test_define_crossing_both_directions(expression):
    units = UnitHierarchy()
    units.define(expression)
    assert units.parents("trial") == ("subject", "stimulus")
    assert set(units.roots()) == {"subject", "stimulus"}


def test_define_reuses_existing_levels(nested):
    nested.define("trial < session * stimulus")
    assert nested.ancestors("trial") == ("site", "subject", "session", "stimulus")
    assert len(nested) == 5


def test_adding_a_parent_later_keeps_topological_order():
    units = UnitHierarchy()
    units.define("subject > session")
    units.define("site > subject")
    assert [lvl.name for lvl in units.levels] == ["site", "subject", "session"]
    assert units.key_columns("session") == ["site", "subject", "session"]


@pytest.mark.parametrize(
    ("expression", "match"),
    [
        ("a > b < c", "mix"),
        ("a > > b", "Malformed"),
        ("", "non-empty"),
        ("1abc", "Invalid level name"),
        ("value", "reserved"),
    ],
)
def test_define_rejects_bad_expressions(expression, match):
    with pytest.raises(ValueError, match=match):
        UnitHierarchy().define(expression)


def test_cycles_are_rejected(nested):
    with pytest.raises(ValueError, match="cycle"):
        nested.add_level("site", parents="session")


def test_unknown_parent_and_level():
    units = UnitHierarchy()
    with pytest.raises(KeyError, match="Unknown parent"):
        units.add_level("session", parents="subject")
    with pytest.raises(KeyError, match="Unknown level"):
        units.level("nope")


def test_cannot_add_parents_once_units_exist(nested):
    nested.add_units("site", ["A"])
    nested.add_level("region")
    with pytest.raises(ValueError, match="already have units"):
        nested.add_level("site", parents="region")
    nested.add_units("subject", pd.DataFrame({"site": ["A"], "subject": ["s1"]}))
    with pytest.raises(ValueError, match="already have units"):
        nested.add_level("subject", parents="region")


# -- Units ----------------------------------------------------------------------------


def test_add_root_units_from_list(nested):
    assert nested.add_units("site", ["A", "B"]) == 2
    assert nested.add_units("site", ["B", "C"]) == 1  # existing units are skipped
    assert nested.ids("site")["site"].tolist() == ["A", "B", "C"]


def test_ids_may_repeat_under_different_parents(nested):
    df = pd.DataFrame({"site": ["A", "A", "B"], "subject": ["s1", "s2", "s1"]})
    nested.add_units("site", ["A", "B"])
    assert nested.add_units("subject", df) == 3
    assert nested.n_units("subject") == 3


def test_missing_parent_raises_unless_create_parents(nested):
    df = pd.DataFrame({"site": ["A"], "subject": ["s1"], "session": [1]})
    with pytest.raises(KeyError, match="unknown subject units"):
        nested.add_units("session", df)
    assert nested.add_units("session", df, create_parents=True) == 1
    assert nested.n_units("site") == 1
    assert nested.n_units("subject") == 1


def test_missing_columns(nested):
    with pytest.raises(ValueError, match="Missing column 'subject'"):
        nested.add_units("subject", pd.DataFrame({"site": ["A"]}))
    with pytest.raises(ValueError, match="every subject must name its site"):
        nested.add_units("subject", pd.DataFrame({"subject": ["s1"]}))


def test_parent_ids_resolved_without_redundant_columns(nested):
    nested.add_units(
        "subject", pd.DataFrame({"site": ["A", "B"], "subject": ["s1", "s2"]}), create_parents=True
    )
    # subject ids are unique here, so `site` isn't needed to add sessions
    nested.add_units("session", pd.DataFrame({"subject": ["s1", "s2"], "session": [1, 1]}))
    assert nested.ids("session").to_dict("list") == {
        "site": ["A", "B"],
        "subject": ["s1", "s2"],
        "session": [1, 1],
    }


def test_ambiguous_parent_asks_for_more_columns(nested):
    nested.add_units(
        "subject", pd.DataFrame({"site": ["A", "B"], "subject": ["s1", "s1"]}), create_parents=True
    )
    with pytest.raises(ValueError, match=r"Add column\(s\) \['site'\]"):
        nested.add_units("session", pd.DataFrame({"subject": ["s1"], "session": [1]}))


def test_unit_id_types(nested):
    nested.add_units("site", pd.DataFrame({"site": [1.0, 2.0]}))  # integral floats become ints
    assert nested.ids("site")["site"].dtype == np.int64
    with pytest.raises(TypeError, match="non-integer"):
        nested.add_units("site", pd.DataFrame({"site": [1.5]}))
    with pytest.raises(TypeError, match="all integers or all strings"):
        nested.add_units("site", pd.DataFrame({"site": pd.Series([1, "a"], dtype=object)}))
    with pytest.raises(TypeError, match="site ids are ints, got strs"):
        nested.add_units("site", ["A"])
    with pytest.raises(ValueError, match="missing unit ids"):
        nested.add_units("site", pd.DataFrame({"site": [3, None]}))
    with pytest.raises(TypeError, match="booleans"):
        nested.add_units("site", [True])


def test_crossed_units_keep_both_parents(crossed):
    trials = pd.DataFrame({"subject": ["s1", "s1", "s2"], "stimulus": ["x", "y", "x"], "trial": [1, 2, 1]})
    assert crossed.add_units("trial", trials, create_parents=True) == 3
    assert crossed.ids("trial").to_dict("list") == trials[["subject", "stimulus", "trial"]].to_dict("list")


def test_inconsistent_shared_ancestor_is_rejected():
    units = UnitHierarchy()
    units.define("site > subject")
    units.define("site > scanner")
    units.define("run < subject * scanner")
    units.add_units("subject", pd.DataFrame({"site": ["A"], "subject": ["s1"]}), create_parents=True)
    units.add_units("scanner", pd.DataFrame({"site": ["B"], "scanner": ["mri"]}), create_parents=True)
    with pytest.raises(ValueError, match="parents disagree"):
        units.add_units("run", pd.DataFrame({"subject": ["s1"], "scanner": ["mri"], "run": [1]}))


# -- Lookup ----------------------------------------------------------------------------------


def test_lookup(nested):
    df = pd.DataFrame({"site": ["A", "A", "B"], "subject": ["s1", "s2", "s1"]})
    nested.add_units("subject", df, create_parents=True)
    query = pd.DataFrame({"site": ["B", "A", "A"], "subject": ["s1", "s1", "s2"]})
    np.testing.assert_array_equal(nested.lookup("subject", query), [2, 0, 1])
    np.testing.assert_array_equal(nested.lookup("subject", pd.DataFrame({"subject": ["s2"]})), [1])
    with pytest.raises(KeyError, match="unknown subject"):
        nested.lookup("subject", pd.DataFrame({"subject": ["s9"]}))
    with pytest.raises(ValueError, match="ambiguous"):
        nested.lookup("subject", pd.DataFrame({"subject": ["s1"]}))


# -- Paths ---------------------------------------------------------------------------------


def test_paths_up_down_and_through_shared_children():
    units = UnitHierarchy()
    units.define("site > subject > session")
    units.define("trial < session * stimulus")
    assert units.path("session", "site") == ("session", "subject", "site")
    assert units.path("site", "session") == ("site", "subject", "session")
    assert units.path("subject", "stimulus") == ("subject", "session", "trial", "stimulus")
    assert units.path("subject", "subject") == ("subject",)


def test_unrelated_and_ambiguous_paths():
    units = UnitHierarchy()
    units.define("subject")
    units.define("stimulus")
    with pytest.raises(ValueError, match="not related"):
        units.path("subject", "stimulus")
    units.define("a > b > d")
    units.define("a > c > d")
    assert len(units.paths("a", "d")) == 2
    with pytest.raises(ValueError, match="Several ways"):
        units.path("a", "d")


def test_map_units_up_and_crossed(crossed):
    trials = pd.DataFrame(
        {"subject": ["s1", "s1", "s2", "s2"], "stimulus": ["x", "y", "x", "x"], "trial": [1, 2, 1, 2]}
    )
    crossed.add_units("trial", trials, create_parents=True)
    up = crossed.map_units("trial", "subject")
    assert up["target"].tolist() == [0, 0, 1, 1]
    # s1 saw x and y; s2 saw only x (twice -> one pair)
    pairs = crossed.map_units("subject", "stimulus")
    assert pairs.to_dict("list") == {"source": [0, 0, 1], "target": [0, 1, 0]}


def test_repr(nested):
    nested.add_units("site", ["A"])
    assert "subject < site: 0 units" in repr(nested)
    assert "site: 1 units" in repr(nested)
    assert repr(UnitHierarchy()) == "UnitHierarchy(no levels)"


def test_levels_to_list(crossed):
    assert crossed.levels_to_list()[-1] == {
        "name": "trial",
        "parents": ["subject", "stimulus"],
        "description": "",
    }
