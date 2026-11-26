import numpy as np
import pandas as pd
import pytest

import synaptome as syn
from synaptome.study import LEVEL_REDUCERS, REDUCERS, Dim
from synaptome.study.reduce import parse_reduce, reduce_dim, reduce_level

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")


@pytest.fixture
def curves():
    """Ragged weight curves: s1 at weeks 0, 6, 12 (12 missing); s2 at 0 and 12; s3 only missing values."""
    s = syn.Study()
    s.add_units("subject", pd.DataFrame({"subject": ["s1", "s2", "s3"], "group": ["c", "t", "t"]}))
    s.add(
        "weight",
        pd.DataFrame(
            {
                "subject": ["s1", "s1", "s1", "s2", "s2", "s3"],
                "time": [0, 6, 12, 12, 0, 0],  # s2 given out of order
                "weight": [80.0, 81.0, np.nan, 93.0, 90.0, np.nan],
            }
        ),
    )
    return s


def reduced(study, how):
    return study.to_df("weight", reduce={"time": how}).set_index("subject")["weight"]


# -- The spec ---------------------------------------------------------------------------


def test_parse_reduce():
    spec = parse_reduce({"time": "slope", "visit": ("at", 12), "run": ["at", "r1"]})
    assert [spec["time"][0], spec["visit"], spec["run"]] == ["slope", ("at", 12), ("at", "r1")]
    assert parse_reduce(None) == {}
    assert set(LEVEL_REDUCERS) < set(REDUCERS)


@pytest.mark.parametrize(
    "spec, match",
    [
        ({"time": "average"}, "Unknown reducer 'average'"),
        ({"time": "at"}, r"needs a coordinate: write \{'time': \('at', <coordinate>\)\}"),
        ({"time": ("mean", 3)}, r"a name or \('at', coordinate\)"),
        ({"time": ("at", 1, 2)}, r"a name or \('at', coordinate\)"),
    ],
)
def test_parse_reduce_errors(spec, match):
    with pytest.raises(ValueError, match=match):
        parse_reduce(spec)


# -- Each reducer on ragged coordinates with missing values ------------------------------


@pytest.mark.parametrize(
    "how, expected",
    [
        ("mean", [80.5, 91.5, np.nan]),
        ("median", [80.5, 91.5, np.nan]),
        ("sum", [161.0, 183.0, np.nan]),  # nothing observed: missing, not 0
        ("slope", [1 / 6, 0.25, np.nan]),
        ("auc", [6 * (80 + 81) / 2, 12 * (90 + 93) / 2, np.nan]),
        ("first", [80.0, 90.0, np.nan]),  # s2's coordinates are sorted first
        ("last", [81.0, 93.0, np.nan]),  # s1's last *observed* value
        (("at", 12), [np.nan, 93.0, np.nan]),
        (("at", 0), [80.0, 90.0, np.nan]),
    ],
)
def test_reducers(curves, how, expected):
    out = reduced(curves, how)
    assert out.index.tolist() == ["s1", "s2", "s3"]
    np.testing.assert_allclose(out.to_numpy(dtype=float), expected)


def test_count_is_an_integer_of_observed_values(curves):
    out = reduced(curves, "count")
    assert out.tolist() == [2, 2, 0]
    assert out.dtype == np.int64


def test_slope_and_auc_against_numpy():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 10, size=7))
    y = 3 + 0.7 * t + rng.normal(size=7)
    frame = pd.DataFrame({"u": 1, "t": t[::-1], "y": y[::-1]})  # unsorted on purpose
    slope = reduce_dim(frame, "y", "t", ("slope", None), ["u"])["y"].item()
    auc = reduce_dim(frame, "y", "t", ("auc", None), ["u"])["y"].item()
    assert slope == pytest.approx(np.polyfit(t, y, 1)[0])
    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz  # noqa: NPY201 (NumPy < 2)
    assert auc == pytest.approx(trapezoid(y, t))


def test_slope_and_auc_need_two_points():
    frame = pd.DataFrame({"u": [1, 2], "t": [0.0, 3.0], "y": [1.0, 2.0]})  # one point per unit
    for how in ("slope", "auc"):
        assert reduce_dim(frame, "y", "t", (how, None), ["u"])["y"].isna().all()


def test_slope_with_tied_coordinates_is_missing():
    frame = pd.DataFrame({"u": [1, 1], "t": [2.0, 2.0], "y": [1.0, 3.0]})
    assert reduce_dim(frame, "y", "t", ("slope", None), ["u"])["y"].isna().all()


def test_reduce_keeps_other_dimensions():
    s = syn.Study()
    s.units.define("region")
    s.add(
        "acc",
        pd.DataFrame(
            {
                "region": [1] * 4,
                "method": ["a", "a", "b", "b"],
                "snr": [5, 10, 5, 10],
                "acc": [0.1, 0.3, 0.5, 0.9],
            }
        ),
    )
    out = s.to_df("acc", reduce={"snr": ("at", 10)})
    assert out.columns.tolist() == ["region", "method", "acc"]
    assert out["acc"].tolist() == [0.3, 0.9]


def test_empty_variable_reduces_to_empty(curves):
    curves.variables.define("score", level="subject", dims=["item"])
    for how in ("mean", "slope", "count"):
        out = curves.to_df("score", reduce={"item": how})
        assert out.columns.tolist() == ["subject", "score"]
        assert out.empty


# -- Errors -----------------------------------------------------------------------------


def test_at_unknown_coordinate_everywhere_raises(curves):
    with pytest.raises(ValueError, match=r"No coordinate 7 along 'time'"):
        reduced(curves, ("at", 7))


def test_numeric_reducers_refuse_categories():
    s = syn.Study()
    s.units.define("subject")
    s.add("mood", pd.DataFrame({"subject": ["a", "a"], "day": [1, 2], "mood": ["ok", "bad"]}))
    with pytest.raises(TypeError, match=r"Can't reduce dimension 'day' with 'mean'.*'count', 'first'"):
        s.to_df("mood", reduce={"day": "mean"})
    assert s.to_df("mood", reduce={"day": "last"})["mood"].tolist() == ["bad"]
    assert s.to_df("mood", reduce={"day": "count"})["mood"].tolist() == [2]


def test_slope_needs_numeric_coordinates():
    s = syn.Study()
    s.units.define("subject")
    s.add("x", pd.DataFrame({"subject": ["a", "a"], "cond": ["u", "v"], "x": [1.0, 2.0]}))
    with pytest.raises(TypeError, match="coordinates aren't numeric"):
        s.to_df("x", reduce={"cond": "slope"})


def test_reduce_names_must_be_used(curves):
    with pytest.raises(ValueError, match=r"`reduce` names \['visit'\]"):
        curves.to_df("weight", reduce={"visit": "mean"})


# -- Unit levels ------------------------------------------------------------------------


@pytest.fixture
def nested():
    """site > subject > session > trial; rt at trial with dims (block,)."""
    s = syn.Study()
    s.units.define("site > subject > session > trial")
    rows = []
    for subject, base in [("s1", 0.0), ("s2", 10.0)]:
        for session in (1, 2):
            for trial in (1, 2, 3):
                for block in (1, 2):
                    rows.append(("A", subject, session, trial, block, base + session * trial + block))
    s.add("rt", pd.DataFrame(rows, columns=["site", "subject", "session", "trial", "block", "rt"]))
    s.add_units("subject", pd.DataFrame({"site": ["A", "A"], "subject": ["s1", "s2"], "arm": ["x", "y"]}))
    return s


def test_level_reduction_bottom_up(nested):
    out = nested.to_df("rt", reduce={"trial": "mean", "session": "mean"})
    assert out.columns.tolist() == ["site", "subject", "block", "rt"]
    # trial mean per session: session * 2 + block; session mean of that: 3 + block
    expected = {("s1", 1): 4.0, ("s1", 2): 5.0, ("s2", 1): 14.0, ("s2", 2): 15.0}
    got = out.set_index(["subject", "block"])["rt"].to_dict()
    assert got == expected


def test_level_reduction_then_join(nested):
    out = nested.to_df("rt", reduce={"block": "sum", "trial": "median", "session": "count"}, with_=["arm"])
    assert out.columns.tolist() == ["site", "subject", "rt", "arm"]
    assert out["rt"].tolist() == [2, 2]
    assert out["arm"].tolist() == ["x", "y"]


def test_level_reduction_errors(nested):
    with pytest.raises(ValueError, match="'trial' can't be reduced with 'slope': units have no order"):
        nested.to_df("rt", reduce={"trial": "slope"})
    with pytest.raises(ValueError, match=r"Can't reduce level\(s\) \['subject'\].*one after the other"):
        nested.to_df("rt", reduce={"trial": "mean", "subject": "mean"})
    with pytest.raises(ValueError, match="'site' of 'arm': it is a root level"):
        nested.to_df("arm", reduce={"subject": "mean", "site": "mean"})


def test_table_with_reduce(nested):
    table = nested.table(
        "subject", ["arm", "rt"], reduce={"block": "mean", "trial": "mean", "session": "mean"}
    )
    assert table.columns.tolist() == ["site", "subject", "arm", "rt"]
    assert table["rt"].tolist() == [4.5, 14.5]  # 3 + mean block (1.5)


def test_table_pseudo_replication_guard(nested):
    with pytest.raises(ValueError, match=r"several values per subject\. Reduce level\(s\) \['session'\]"):
        nested.table("subject", ["rt"], reduce={"block": "mean", "trial": "mean"})
    with pytest.raises(ValueError, match=r"has dimension\(s\) \['block'\]: reduce them"):
        nested.table("subject", ["rt"], reduce={"trial": "mean", "session": "mean"})


def test_crossed_level_reduces_into_the_parent_on_the_way():
    s = syn.Study()
    s.units.define("trial < subject * stimulus")
    s.add_units("subject", ["a", "b"])
    s.add_units("stimulus", pd.DataFrame({"stimulus": ["x", "y"], "condition": ["easy", "hard"]}))
    trials = pd.DataFrame(
        {
            "subject": ["a", "a", "a", "b", "b"],
            "stimulus": ["x", "x", "y", "x", "y"],
            "trial": [1, 2, 3, 1, 2],
            "rt": [1.0, 2.0, 6.0, 3.0, 5.0],
        }
    )
    s.add("rt", trials)
    with pytest.raises(ValueError, match=r"several parents \['subject', 'stimulus'\].*table\(level"):
        s.to_df("rt", reduce={"trial": "mean"})
    by_subject = s.table("subject", ["rt"], reduce={"trial": "mean"})
    assert by_subject["rt"].tolist() == [3.0, 4.0]
    by_stimulus = s.table("stimulus", ["condition", "rt"], reduce={"trial": "count"})
    assert by_stimulus["rt"].tolist() == [3, 2]


def test_reduce_level_function_directly():
    frame = pd.DataFrame({"subject": ["a", "a", "b"], "trial": [1, 2, 1], "y": [1.0, np.nan, 4.0]})
    out = reduce_level(frame, "y", "trial", ("mean", None), ["subject"])
    assert out["y"].tolist() == [1.0, 4.0]


def test_reducers_follow_the_dimension_scale():
    s = syn.Study()
    s.units.define("subject")
    s.variables.define(
        "x", level="subject", dims=[Dim("channel", scale="nominal"), Dim("visit", scale="ordinal")]
    )
    s.add(
        "x",
        pd.DataFrame(
            {"subject": ["a"] * 4, "channel": [1, 2, 1, 2], "visit": [1, 1, 2, 2], "x": [1.0, 2.0, 3.0, 5.0]}
        ),
    )
    with pytest.raises(ValueError, match=r"Can't take the slope along 'channel': its scale is nominal"):
        s.to_df("x", reduce={"channel": "slope"})
    with pytest.raises(ValueError, match=r"Can't take the last value along 'channel': it is nominal"):
        s.to_df("x", reduce={"channel": "last"})
    with pytest.raises(ValueError, match=r"Can't take the auc along 'visit': its scale is ordinal"):
        s.to_df("x", reduce={"visit": "auc"})
    last = s.to_df("x", reduce={"visit": "last", "channel": "mean"})
    assert last["x"].tolist() == [4.0]
    assert s.to_df("x", reduce={"channel": ("at", 2), "visit": "first"})["x"].tolist() == [2.0]


def test_first_and_last_refuse_unordered_labels():
    s = syn.Study()
    s.units.define("subject")
    s.add("x", pd.DataFrame({"subject": ["a", "a"], "cond": ["u", "v"], "x": [1.0, 2.0]}))
    with pytest.raises(ValueError, match="'cond': it is nominal"):
        s.to_df("x", reduce={"cond": "first"})


def test_mean_and_sum_of_booleans():
    s = syn.Study()
    s.units.define("subject > trial")
    s.add(
        "ok",
        pd.DataFrame(
            {"subject": ["a", "a", "a", "b"], "trial": [1, 2, 3, 1], "ok": [True, False, True, False]}
        ),
    )
    table = s.table("subject", ["ok"], reduce={"trial": "mean"})
    np.testing.assert_allclose(table["ok"], [2 / 3, 0.0])
    assert s.table("subject", ["ok"], reduce={"trial": "sum"})["ok"].tolist() == [2.0, 0.0]
    with pytest.raises(TypeError, match="Can't reduce level 'trial' with 'median'"):
        s.table("subject", ["ok"], reduce={"trial": "median"})
