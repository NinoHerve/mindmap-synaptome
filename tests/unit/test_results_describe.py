import numpy as np
import pandas as pd
import pytest

import synaptome as syn
from synaptome import datasets
from synaptome.results import DescribeResult

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")


def test_interval_outcome_against_pandas():
    study = datasets.case_control(n_per_group=10)
    q = study.compare("score", by="group")
    d = q.describe()
    assert isinstance(d, DescribeResult)
    data = q.data
    control = data.loc[data["group"] == "control", "score"]
    row = d.table.set_index("group").loc["control"]
    assert row["n"] == 10 and row["missing"] == 0
    assert row["mean"] == pytest.approx(control.mean())
    assert row["sd"] == pytest.approx(control.std(ddof=1))
    assert (row["q1"], row["median"], row["q3"]) == pytest.approx(tuple(control.quantile([0.25, 0.5, 0.75])))
    assert (row["min"], row["max"]) == (control.min(), control.max())


def test_without_groups_and_along_a_dimension():
    study = datasets.longitudinal(n_per_group=5)
    assert len(study.distribution("weight", subset={"week": 0}).describe().table) == 1
    along = study.compare_along("weight", by="group", along="week").describe().table
    assert list(along.columns[:2]) == ["group", "week"] and len(along) == 2 * 7


@pytest.fixture
def small():
    s = syn.Study()
    s.units.define("subject")
    s.variables.define("item", level="subject", dtype="int", dims=["cond"], scale="ordinal", range=(1, 5))
    s.variables.define("ok", level="subject", dtype="bool", dims=["cond"])
    frame = pd.DataFrame({"subject": np.repeat(["a", "b", "c"], 2), "cond": ["u", "v"] * 3})
    s.add("item", frame.assign(item=[1, 3, 2, 5, 4, 4]))
    s.add("ok", frame.assign(ok=[True, False, True, True, False, True]))
    return s


def test_columns_follow_the_scale(small):
    ordinal = small.compare("item", by="cond").describe().table
    assert list(ordinal.columns) == ["cond", "n", "missing", "median", "q1", "q3", "min", "max"]
    binary = small.compare("ok", by="cond").describe().table
    assert list(binary.columns) == ["cond", "n", "missing", "proportion"]
    assert binary["proportion"].tolist() == pytest.approx([2 / 3, 2 / 3])
    assert small.compare("item", by="cond").describe().method["scale"] == "ordinal"


def test_nominal_is_refused():
    s = syn.Study()
    s.units.define("subject")
    s.variables.define("colour", level="subject", dtype="category", dims=["cond"], categories=("r", "g", "b"))
    s.add(
        "colour",
        pd.DataFrame({"subject": ["a", "a", "b", "b"], "cond": ["u", "v"] * 2, "colour": list("rgbr")}),
    )
    with pytest.raises(ValueError, match="nominal with more than two categories"):
        s.compare("colour", by="cond").describe()


def test_round_trip(tmp_path):
    d = datasets.crossover(n_subjects=6).compare("score", by="condition").describe()
    loaded = syn.load_result(d.save(tmp_path / "d.synr"))
    assert isinstance(loaded, DescribeResult)
    pd.testing.assert_frame_equal(loaded.table, d.table)
