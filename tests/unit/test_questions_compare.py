import pandas as pd
import pytest

import synaptome as syn
from synaptome import datasets

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")


@pytest.fixture(scope="module")
def bench():
    return datasets.simulation_benchmark(n_regions=4, n_runs=2, n_boot=2)


def ask(study, **kwargs):
    return study.compare("accuracy", by="method", subset={"snr": 10}, reduce={"run": "mean"}, **kwargs)


def test_default_pairs_are_every_pair_in_group_order(bench):
    design = ask(bench).design
    assert design.groups == ("a", "b", "wcset")
    assert design.pairs == (("a", "b"), ("a", "wcset"), ("b", "wcset"))
    assert design.reference is None


def test_reference_pairs_put_the_reference_first(bench):
    design = ask(bench, reference="wcset").design
    assert design.pairs == (("wcset", "a"), ("wcset", "b"))
    assert design.reference == "wcset"


def test_explicit_pairs_keep_their_orientation(bench):
    design = ask(bench, pairs=[("b", "wcset"), ("a", "wcset")]).design
    assert design.pairs == (("b", "wcset"), ("a", "wcset"))


@pytest.mark.parametrize(
    ("pairs", "match"),
    [
        ([("a",)], r"Each pair is two levels \(a, b\)"),
        ([("a", "a")], "two different levels"),
        ([("a", "b"), ("a", "b")], "the same pair twice"),
        ([], "`pairs` is empty"),
    ],
)
def test_invalid_pairs(bench, pairs, match):
    with pytest.raises(ValueError, match=match):
        ask(bench, pairs=pairs)


def test_by_must_be_a_name(bench):
    with pytest.raises(TypeError, match="`by` must be the name"):
        bench.compare("accuracy", by=["method"])


def test_pair_data_paired_and_independent(bench):
    q = ask(bench, reference="wcset")
    pair = q.pair_data("wcset", "a")
    assert pair.columns.tolist() == ["region", "wcset", "a"]
    data = q.data
    assert pair["a"].tolist() == data.loc[data["method"] == "a", "accuracy"].tolist()
    with pytest.raises(ValueError, match=r"Pair \('wcset', 'z'\) isn't among the levels of 'method'"):
        q.pair_data("wcset", "z")
    with pytest.raises(ValueError, match="two different levels"):
        q.pair_data("a", "a")

    cc = datasets.case_control(n_per_group=3).compare("score", by="group")
    rows = cc.pair_data("patient", "control")
    assert rows.columns.tolist() == ["subject", "group", "score"]
    assert len(rows) == 6


def test_binary_outcome_kept_binary():
    s = syn.Study()
    s.add(
        "ok",
        pd.DataFrame(
            {"subject": ["a", "a", "b", "b"], "cond": ["u", "v"] * 2, "ok": [True, False, True, True]}
        ),
        level="subject",
    )
    design = s.compare("ok", by="cond").design
    assert design.binary and design.scale == "nominal"
    assert design.n_per_pair == {("u", "v"): 2}


def test_numeric_factor_levels_from_a_dimension():
    s = syn.Study()
    s.add(
        "x",
        pd.DataFrame({"subject": ["a", "a", "b", "b"], "dose": [10, 5] * 2, "x": [1.0, 2.0, 3.0, 4.0]}),
        level="subject",
    )
    assert s.compare("x", by="dose").design.groups == (5, 10)
