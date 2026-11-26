import time

import numpy as np
import pandas as pd
import pytest

import synaptome as syn
from synaptome import datasets

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")


def same(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    expected = expected.reset_index(drop=True)
    for c in expected.columns:
        if isinstance(expected[c].dtype, pd.CategoricalDtype):
            expected[c] = expected[c].astype(object)
    pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected, check_dtype=False)


# -- Design detection on every toy study (DESIGN 13) -------------------------------------------

CASES = [
    ("case_control", {"outcome": "score", "by": "group"}, False, "between", "subject"),
    ("crossover", {"outcome": "score", "by": "condition"}, True, "dimension", "subject"),
    (
        "longitudinal",
        {"outcome": "weight", "by": "group", "reduce": {"week": "slope"}},
        False,
        "between",
        "subject",
    ),
    (
        "simulation_benchmark",
        {"outcome": "accuracy", "by": "method", "subset": {"snr": 10}, "reduce": {"run": "mean"}},
        True,
        "dimension",
        "region",
    ),
    (
        "timepoint_pairing",
        {"outcome": "correlation", "by": "method", "subset": {"subject": "s01"}, "unit": "time"},
        True,
        "dimension",
        "time",
    ),
    (
        "repeated_trials",
        {"outcome": "erp", "by": "group", "subset": {"time": 300}, "reduce": {"trial": "mean"}},
        False,
        "between",
        "subject",
    ),
    (
        "crossed",
        {"outcome": "rt", "by": "condition", "reduce": {"trial": "mean"}, "unit": "subject"},
        True,
        "crossed",
        "subject",
    ),
    (
        "crossed",
        {"outcome": "rt", "by": "condition", "reduce": {"trial": "mean"}, "unit": "stimulus"},
        False,
        "between",
        "stimulus",
    ),
    (
        "method_comparison",
        {"outcome": "error", "by": "method", "subset": {"sensors": "eeg"}, "reduce": {"source": "median"}},
        True,
        "dimension",
        "subject",
    ),
]


@pytest.mark.parametrize(("generator", "roles", "paired", "role", "unit"), CASES)
def test_design_detected_on_every_toy_study(generator, roles, paired, role, unit):
    study = getattr(datasets, generator)()
    roles = dict(roles)
    q = study.compare(roles.pop("outcome"), **roles)
    assert q.design.paired is paired
    assert q.design.factor_role == role
    assert q.design.unit == unit
    assert q.design.unit_is_dimension is (generator == "timepoint_pairing")


# -- The analysis table equals a hand-built pandas table --------------------------------------


def test_case_control_table():
    study = datasets.case_control()
    q = study.compare("score", by="group")
    expected = study.to_df("score").merge(study.to_df("group"))[["subject", "group", "score"]]
    same(q.data, expected.sort_values(["subject", "group"]))
    assert q.design.n_per_group == {"control": 30, "patient": 30}


def test_crossover_table_is_long_and_paired():
    study = datasets.crossover(n_subjects=6)
    q = study.compare("score", by="condition")
    same(q.data, study.to_df("score").sort_values(["subject", "condition"]))
    assert q.design.groups == ("drug", "placebo")
    assert q.design.pairs == (("drug", "placebo"),)


def test_longitudinal_slopes_by_hand():
    study = datasets.longitudinal(n_per_group=4, missing=0.2, seed=3)
    q = study.compare("weight", by="group", reduce={"week": "slope"})
    raw = study.to_df("weight")
    slopes = raw.groupby("subject").apply(
        lambda g: np.polyfit(g["week"], g["weight"], 1)[0], include_groups=False
    )
    expected = study.to_df("group").assign(weight=lambda d: d["subject"].map(slopes))
    same(q.data, expected[["subject", "group", "weight"]])


def test_benchmark_runs_averaged_per_region():
    study = datasets.simulation_benchmark(n_regions=3, n_runs=4, n_boot=2)
    q = study.compare("accuracy", by="method", subset={"snr": 10}, reduce={"run": "mean"})
    raw = study.to_df("accuracy")
    expected = raw[raw["snr"] == 10].groupby(["region", "method"], as_index=False)["accuracy"].mean()
    same(q.data, expected)
    assert q.design.replicates == ("accuracy_boot",)


def test_repeated_trials_evoked_value_per_subject():
    study = datasets.repeated_trials(n_per_group=3, n_trials=4)
    q = study.compare("erp", by="group", subset={"time": 300}, reduce={"trial": "mean"})
    raw = study.to_df("erp")
    evoked = raw[raw["time"] == 300].groupby("subject", as_index=False)["erp"].mean()
    expected = evoked.merge(study.to_df("group"))[["subject", "group", "erp"]]
    same(q.data, expected)


@pytest.mark.parametrize("unit", ["subject", "stimulus"])
def test_crossed_means_per_unit_and_condition(unit):
    study = datasets.crossed(n_subjects=4, n_stimuli=6, n_repeats=2)
    q = study.compare("rt", by="condition", reduce={"trial": "mean"}, unit=unit)
    raw = study.to_df("rt").merge(study.to_df("condition"))
    raw["condition"] = raw["condition"].astype(object)
    expected = raw.groupby([unit, "condition"], as_index=False)["rt"].mean()
    same(q.data, expected)


def test_timepoint_pairing_on_time_within_one_subject():
    study = datasets.timepoint_pairing(n_subjects=2, n_times=20)
    q = study.compare("correlation", by="method", subset={"subject": "s02"}, unit="time")
    raw = study.to_df("correlation")
    expected = raw[raw["subject"] == "s02"].sort_values(["subject", "time", "method"])
    same(q.data, expected[["subject", "time", "method", "correlation"]])
    assert q.design.ordered_unit
    assert q.design.n_units == 20


# -- The manuscript case: complete cases per pair -----------------------------------------------


def test_method_comparison_complete_cases_per_pair():
    study = datasets.method_comparison()
    q = study.compare(
        "error",
        by="method",
        reference="proposed",
        subset={"sensors": "eeg"},
        reduce={"source": "median"},
        higher_is_better=False,
    )
    raw = study.to_df("error")
    expected = raw[raw["sensors"] == "eeg"].groupby(["subject", "method"], as_index=False)["error"].median()
    same(q.data, expected)
    planted = {
        tuple(e["contrast"]): e["n"] for e in study.info.extra["planted"] if e["subset"] == {"sensors": "eeg"}
    }
    assert q.design.n_per_pair == {
        ("proposed", "alternative"): planted[("alternative", "proposed")],
        ("proposed", "baseline"): planted[("proposed", "baseline")],
    }
    assert q.design.n_per_pair == {("proposed", "alternative"): 11, ("proposed", "baseline"): 16}
    pair = q.pair_data("proposed", "alternative")
    assert pair.columns.tolist() == ["subject", "proposed", "alternative"]
    assert len(pair) == 11 and not pair.isna().any().any()
    assert len(q.pair_data("proposed", "baseline")) == 16
    assert q.design.higher_is_better is False


# -- Subsets -----------------------------------------------------------------------------------


@pytest.fixture
def small():
    s = syn.Study("small")
    s.add_units(
        "subject",
        pd.DataFrame(
            {"subject": ["a", "b", "c", "d"], "group": ["x", "x", "y", "y"], "site": ["n", "s", "n", "s"]}
        ),
    )
    s.add(
        "score",
        pd.DataFrame(
            {
                "subject": ["a", "a", "b", "b", "c", "c", "d", "d"],
                "time": [0, 1, 0, 1, 0, 1, 0, 1],
                "score": [1.0, 2.0, 3.0, np.nan, 5.0, 6.0, 7.0, 8.0],
            }
        ),
    )
    return s


def test_subset_by_coordinate_level_id_variable_and_slice(small):
    q = small.compare("score", by="group", subset={"time": 1})
    assert q.data["score"].tolist() == [2.0, 6.0, 8.0]  # b's missing value dropped
    q = small.compare("score", by="group", subset={"time": slice(1, None), "subject": ["a", "c"]})
    assert q.data["subject"].tolist() == ["a", "c"]
    q = small.compare("score", by="group", subset={"time": {"between": [0, 0]}, "site": "n"})
    assert q.data["subject"].tolist() == ["a", "c"]
    assert q.design.n_per_group == {"x": 1, "y": 1}


def test_nan_and_single_unit_per_group(small):
    q = small.compare("score", by="group", subset={"time": 1, "subject": ["b", "c"]})
    with pytest.raises(ValueError, match=r"Only 1 level of 'group' is left \(\['y'\]\)"):
        _ = q.design  # b's only value is missing


def test_ragged_coordinates_are_fine():
    study = datasets.longitudinal(n_per_group=5, missing=0.4, seed=4)
    q = study.compare("weight", by="group", reduce={"week": "last"})
    assert q.design.n_units == 10


def test_paired_dimension_pair_with_missing_values():
    s = syn.Study()
    s.add(
        "x",
        pd.DataFrame(
            {
                "subject": ["a", "a", "b", "b", "c"],
                "cond": ["u", "v", "u", "v", "u"],
                "x": [1.0, 2.0, 3.0, np.nan, 5.0],
            }
        ),
        level="subject",
    )
    q = s.compare("x", by="cond")
    assert q.design.n_per_pair == {("u", "v"): 1}
    assert q.pair_data("u", "v").to_dict("list") == {"subject": ["a"], "u": [1.0], "v": [2.0]}
    assert q.design.n_per_group == {"u": 3, "v": 1}
    assert q.design.scale_assumed


@pytest.mark.slow
def test_manuscript_size_resolves_quickly():
    study = datasets.method_comparison(n_sources=7000)
    start = time.perf_counter()
    q = study.compare("error", by="method", subset={"sensors": "eeg"}, reduce={"source": "median"})
    assert q.design.n_units == 16
    _ = q.data_key
    # about 0.3 s on a laptop (2026-11); the bound catches a blow-up only
    assert time.perf_counter() - start < 20


def test_several_dimensions_reduced_in_turn():
    study = datasets.method_comparison(n_subjects=4, n_sources=15, n_missing=0)
    q = study.compare("error", by="sensors", reduce={"source": "median", "method": "mean"})
    raw = study.to_df("error")
    medians = raw.groupby(["subject", "method", "sensors"], as_index=False)["error"].median()
    expected = medians.groupby(["subject", "sensors"], as_index=False)["error"].mean()
    same(q.data, expected)
