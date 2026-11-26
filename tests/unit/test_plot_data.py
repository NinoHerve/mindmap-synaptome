import numpy as np
import pandas as pd
import pytest

import synaptome as syn
from synaptome import datasets
from synaptome.plot import _data

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")


@pytest.fixture(scope="module")
def methods():
    return datasets.method_comparison(n_sources=20)


def test_summaries_against_numpy():
    v = np.array([1.0, 2.0, 4.0, 7.0, np.nan])
    s = _data.summarize(v, "mean", "sd")
    assert s["n"] == 4 and s["center"] == pytest.approx(3.5)
    sd = np.std([1, 2, 4, 7], ddof=1)
    assert (s["low"], s["high"]) == pytest.approx((3.5 - sd, 3.5 + sd))
    sem = _data.summarize(v, "mean", "sem")
    assert sem["high"] - sem["center"] == pytest.approx(sd / 2)
    iqr = _data.summarize(v, "median", "iqr")
    assert (iqr["center"], iqr["low"], iqr["high"]) == pytest.approx((3.0, 1.75, 4.75))
    assert np.isnan(_data.summarize([], "mean", "ci")["center"])
    assert _data.summarize([1.0, 0.0, 1.0, 1.0], "proportion", None)["center"] == 0.75
    with pytest.raises(ValueError, match="needs 0/1"):
        _data.summarize([0.5], "proportion", None)


def test_ci_is_the_estimate_interval():
    study = datasets.case_control(n_per_group=12)
    q = study.distribution("score", by="group")
    for center in ("mean", "median"):
        est = q.estimate(center, confidence=0.9).table.set_index("group")
        p = study.plot.point("score", x="group", center=center, interval="ci", confidence=0.9)
        drawn = p.data.set_index("group")
        for g in est.index:
            assert (drawn.loc[g, "low"], drawn.loc[g, "high"]) == pytest.approx(
                (est.loc[g, "ci_low"], est.loc[g, "ci_high"])
            )


@pytest.mark.parametrize(
    ("center", "interval", "match"),
    [
        ("mode", None, "center='mode' isn't supported"),
        ("mean", "range", "interval='range' isn't supported"),
        (None, "sd", "drawn around a center"),
        ("median", "sem", "goes with center='mean'"),
    ],
)
def test_summary_errors(center, interval, match):
    with pytest.raises(ValueError, match=match):
        _data.check_summary(center, interval)


def test_ecdf_against_numpy_sorting():
    v = np.array([3.0, 1.0, 2.0, 2.0, np.nan])
    xs, ys = _data.ecdf(v)
    np.testing.assert_array_equal(xs, np.sort(v[~np.isnan(v)]))
    np.testing.assert_allclose(ys, [0.25, 0.5, 0.75, 1.0])
    grid, med = _data.ecdf_median([[1.0, 2.0], [2.0, 3.0], [1.0, 3.0]])
    np.testing.assert_array_equal(grid, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(med, [0.5, 0.5, 1.0])  # medians of (.5, 0, .5), (1, .5, .5), (1, 1, 1)


def test_bland_altman_by_hand():
    pairs = pd.DataFrame({"ref": [1.0, 2.0, 3.0, 4.0], "new": [1.5, 2.0, 3.5, 5.0]})
    points, s = _data.agreement(pairs, "ref", "new")
    d = np.array([0.5, 0.0, 0.5, 1.0])
    np.testing.assert_allclose(points["difference"], d)
    np.testing.assert_allclose(points["mean"], [1.25, 2.0, 3.25, 4.5])
    assert (s["bias"], s["sd"]) == pytest.approx((d.mean(), d.std(ddof=1)))
    assert (s["low"], s["high"]) == pytest.approx(
        (d.mean() - 1.96 * d.std(ddof=1), d.mean() + 1.96 * d.std(ddof=1))
    )
    assert s["n"] == 4


def test_view_frame_pools_and_says_so(methods):
    view = _data.view_frame(methods, "error", ["method"], subset={"sensors": "eeg"})
    assert view.is_pooled and view.pooled["dims"] == ["source"]
    assert view.pooled["n_units"] == 16 and view.pooled["n_values"] == len(view.frame)
    assert view.describe().startswith(f"{len(view.frame):,} values from 16 subjects, pooled over source")
    unit = _data.view_frame(methods, "error", ["method"], subset={"sensors": "eeg"}, unit="subject")
    assert not unit.is_pooled
    per = methods.to_df("error")
    per = per[per["sensors"] == "eeg"].groupby(["method", "subject"])["error"].mean()
    got = unit.frame.set_index(["method", "subject"])["value"]
    pd.testing.assert_series_equal(got.sort_index(), per.sort_index(), check_names=False)
    med = _data.view_frame(
        methods, "error", ["method"], subset={"sensors": "eeg"}, unit="subject", unit_reduce="median"
    )
    medians = per.index.to_frame(index=False).merge(med.frame, on=["method", "subject"])
    expected = (
        methods.to_df("error").query("sensors == 'eeg'").groupby(["method", "subject"])["error"].median()
    )
    np.testing.assert_allclose(
        medians["value"], expected.loc[list(zip(medians["method"], medians["subject"], strict=True))]
    )


def test_view_frame_joins_and_errors():
    study = datasets.case_control(n_per_group=5)
    view = _data.view_frame(study, "score", ["group"], subset={"group": "patient"})
    assert set(view.frame["group"]) == {"patient"} and view.all_levels["group"] == ["control", "patient"]
    assert not view.is_pooled
    with pytest.raises(ValueError, match="'colour' isn't a dimension of 'score'"):
        _data.view_frame(study, "score", ["colour"])
    with pytest.raises(ValueError, match="No values of 'score' are left after `subset`"):
        _data.view_frame(study, "score", [], subset={"group": "nobody"})
    with pytest.raises(ValueError, match="Unknown unit_reduce 'max'"):
        _data.view_frame(study, "score", [], unit="subject", unit_reduce="max")
    with pytest.raises(ValueError, match="unit='site' isn't a level"):
        _data.view_frame(study, "score", [], unit="site")


def test_unit_must_be_at_or_above():
    s = syn.Study()
    s.units.define("subject > trial")
    s.add("rt", pd.DataFrame({"subject": ["a", "a", "b"], "trial": [1, 2, 1], "rt": [1.0, 2.0, 3.0]}))
    s.add("age", pd.DataFrame({"subject": ["a", "b"], "age": [30.0, 40.0]}))
    with pytest.raises(ValueError, match="unit='trial' isn't at or above the level of 'age'"):
        _data.view_frame(s, "age", [], unit="trial")
    view = _data.view_frame(s, "rt", [], unit="subject")
    assert view.frame.set_index("subject")["value"].to_dict() == {"a": 1.5, "b": 3.0}


def test_moving_average():
    out = _data.moving_average([0, 1, 2, 3], [0.0, 1.0, np.nan, 3.0], 2.0)
    np.testing.assert_allclose(out, [0.5, 0.5, 2.0, 3.0])


def test_levels_order():
    s = pd.Series(["b", "a", "c"])
    assert _data.levels(s) == ["b", "a", "c"]
    assert _data.levels(s, all_levels=["c", "b", "a"]) == ["c", "b", "a"]
    assert _data.levels(s, order=["a", "b"]) == ["a", "b"]
    with pytest.raises(ValueError, match=r"`order` entries \['z'\] aren't in the data"):
        _data.levels(s, order=["z"])


def test_stars_and_effect_labels():
    assert [_data.stars(p) for p in (0.0004, 0.004, 0.04, 0.4, np.nan)] == ["***", "**", "*", "ns", "ns"]
    assert _data.effect_label("rank_biserial", 0.4213) == "r=+0.42"
    assert _data.effect_label("hodges_lehmann", -0.04213) == "HL=-0.0421"
    assert _data.effect_label("odds_ratio", 6.234) == "OR=6.2"
    assert _data.effect_label("cles", np.nan) == "CLES=NA"


def test_annotation_lines():
    row = {"p": 0.02, "p_corrected": 0.0004, "rank_biserial": 0.5, "n": 12, "n_eff": 7.6}
    diffs = np.array([1.0, 2.0, 0.0, -1.0])
    lines = _data.annotation_lines(
        ("stars", "p", "effect", "n", "n_eff", "counts", "winrate"), row, "rank_biserial", diffs
    )
    assert lines == ["***", "p < .001", "r=+0.50", "n = 12", "n_eff = 8", "2/1/1", "+0%"]
    assert _data.check_annotate("stars", ["r"], paired=False) == ("stars",)
    with pytest.raises(ValueError, match="'counts' / 'winrate' need paired units"):
        _data.check_annotate(("counts",), [], paired=False)


def test_oriented_differences():
    pair = pd.DataFrame({"a": [3.0, 1.0], "b": [1.0, 2.0]})
    np.testing.assert_allclose(_data.oriented_differences(pair, "a", "b", "a", True), [2.0, -1.0])
    np.testing.assert_allclose(_data.oriented_differences(pair, "a", "b", "b", True), [-2.0, 1.0])
    np.testing.assert_allclose(_data.oriented_differences(pair, "a", "b", "a", False), [-2.0, 1.0])
