import matplotlib.pyplot as plt
import numpy as np
import pytest

from synaptome import datasets
from synaptome.plot import Plot

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")

EEG = {"sensors": "eeg"}


@pytest.fixture(scope="module")
def methods():
    return datasets.method_comparison(n_sources=30)


@pytest.fixture(scope="module")
def weights():
    return datasets.longitudinal(n_per_group=8)


# -- categorical views -------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["box", "violin", "bar", "point", "strip"])
def test_categorical_views_draw_what_they_report(methods, kind):
    p = getattr(methods.plot, kind)("error", x="method", subset=EEG, unit="subject")
    assert isinstance(p, Plot) and p.kind == kind
    assert p.data["method"].tolist() == ["alternative", "baseline", "proposed"]
    assert p.data["n"].tolist() == [11, 16, 16]  # one value per subject, complete or not
    assert len(p.points) == 43
    if kind in ("bar", "point"):
        means = p.points.groupby("method")["value"].mean()
        np.testing.assert_allclose(p.data["center"], means.loc[p.data["method"]])
    assert p.ax.get_title() == ""  # one value per subject: nothing pooled
    assert [t.get_text() for t in p.ax.get_xticklabels()] == ["alternative", "baseline", "proposed"]


def test_box_statistics_and_pooled_title(methods):
    p = methods.plot.box("error", x="method", subset=EEG)
    values = p.points[p.points["method"] == "baseline"]["value"]
    row = p.data.set_index("method").loc["baseline"]
    assert row["median"] == pytest.approx(values.median())
    assert (row["q1"], row["q3"]) == pytest.approx(tuple(np.percentile(values, [25, 75])))
    assert p.ax.get_title().endswith("values from 16 subjects, pooled over source")
    assert p.data.attrs["pooled"]["dims"] == ["source"]
    assert methods.plot.box("error", x="method", subset=EEG, title="").ax.get_title() == ""


def test_hue_order_labels_and_ax(methods):
    fig, ax = plt.subplots()
    p = methods.plot.bar(
        "error",
        x="method",
        hue="sensors",
        unit="subject",
        order=["proposed", "baseline"],
        labels={"proposed": "ours"},
        ax=ax,
    )
    assert p.ax is ax and p.fig is fig
    assert [t.get_text() for t in ax.get_xticklabels()] == ["ours", "baseline"]
    assert len(p.data) == 2 * 3
    assert p.ax.get_legend() is not None
    with pytest.raises(ValueError, match="needs `x`"):
        methods.plot.box("error", x=None)
    with pytest.raises(ValueError, match="A bar's position is its center"):
        methods.plot.bar("error", x="method", center=None)


# -- lines and scatter -------------------------------------------------------------------------


def test_line_with_bands_and_smoothing(weights):
    p = weights.plot.line("weight", x="week", hue="group", unit="subject")
    assert set(p.data.columns) >= {"group", "week", "n", "center", "low", "high"}
    sub = p.points[(p.points["group"] == "treated") & (p.points["week"] == 12)]["value"]
    row = p.data[(p.data["group"] == "treated") & (p.data["week"] == 12)].iloc[0]
    assert row["center"] == pytest.approx(sub.mean()) and row["n"] == sub.size
    assert len(p.artists["lines"]) == 2 and len(p.artists["intervals"]) == 2
    smooth = weights.plot.line("weight", x="week", hue="group", smooth=4)
    assert {"center_smooth", "low_smooth"} <= set(smooth.data.columns) and smooth.artists["raw"]
    with pytest.raises(ValueError, match="`raw` draws the unsmoothed curve"):
        weights.plot.line("weight", x="week", raw=True)
    with pytest.raises(ValueError, match="`smooth` must be a positive window"):
        weights.plot.line("weight", x="week", smooth=0)


def test_scatter_against_a_coordinate_and_paired(methods):
    p = methods.plot.scatter("error", x="source", hue="method", subset=EEG)
    assert len(p.artists["points"]) == 3
    pair = methods.plot.scatter(
        "error", x="method", pair=("baseline", "proposed"), identity=True, subset=EEG, unit="subject"
    )
    assert list(pair.points.columns) == ["subject", "baseline", "proposed"]
    assert pair.data["n"].item() == 16
    assert pair.ax.get_xlim() == pair.ax.get_ylim()  # equal axes around y = x
    assert "identity" in pair.artists
    with pytest.raises(ValueError, match="'flash' isn't a level of 'method'"):
        methods.plot.scatter("error", x="method", pair=("flash", "proposed"), subset=EEG)
    with pytest.raises(ValueError, match="drop `hue`"):
        methods.plot.scatter("error", x="method", hue="sensors", pair=("baseline", "proposed"))


# -- distributions -----------------------------------------------------------------------------


def test_distribution_and_histogram(methods):
    p = methods.plot.distribution("error", hue="method", subset=EEG)
    assert len(p.artists["lines"]) == 3
    h = methods.plot.histogram("error", hue="method", subset=EEG, hist_kws={"bins": 10})
    counts = h.data.groupby("method")["count"].sum()
    assert counts.to_dict() == h.points.groupby("method").size().to_dict()
    assert h.data.groupby("method").size().eq(10).all()


def test_ecdf_pooled_and_per_unit(methods):
    p = methods.plot.ecdf("error", hue="method", subset=EEG)
    curve = p.data[p.data["method"] == "proposed"]
    values = np.sort(p.points[p.points["method"] == "proposed"]["value"])
    np.testing.assert_array_equal(curve["x"], values)
    assert curve["share"].iloc[-1] == 1.0
    per = methods.plot.ecdf("error", hue="method", subset=EEG, per_unit="subject")
    assert set(per.data["curve"]) == {"median", *[f"s{i:02d}" for i in range(1, 17)]}
    assert len(per.artists["units"]) == 11 + 16 + 16
    with pytest.raises(ValueError, match="per_unit='site' isn't a level"):
        methods.plot.ecdf("error", per_unit="site")


def test_agreement(methods):
    p = methods.plot.agreement("error", by="method", reference="baseline", subset=EEG, unit="subject")
    assert p.data["competitor"].tolist() == ["alternative", "proposed"]
    proposed = p.points[p.points["competitor"] == "proposed"]
    d = proposed["competitor_value"] - proposed["reference_value"]
    row = p.data.set_index("competitor").loc["proposed"]
    assert (row["n"], row["bias"]) == (16, pytest.approx(d.mean()))
    assert row["high"] == pytest.approx(d.mean() + 1.96 * d.std(ddof=1))
    planted = -0.05  # proposed - baseline, planted in the toy study
    assert row["low"] < planted < row["high"]
    one = methods.plot.agreement(
        "error", by="method", reference="baseline", competitor="proposed", subset=EEG
    )
    assert len(one.data) == 1 and one.ax.get_title().endswith("pooled over source")
    with pytest.raises(ValueError, match="reference='flash' isn't a level of 'method'"):
        methods.plot.agreement("error", by="method", reference="flash")


# -- image baselines (compared with `pytest --mpl`) --------------------------------------------


@pytest.fixture(scope="module")
def small():
    return datasets.method_comparison(n_subjects=8, n_sources=20)


@pytest.mark.mpl_image_compare(tolerance=15)
def test_image_box(small):
    return small.plot.box("error", x="method", subset=EEG, unit="subject").fig


@pytest.mark.mpl_image_compare(tolerance=15)
def test_image_ecdf(small):
    return small.plot.ecdf("error", hue="method", subset=EEG, per_unit="subject").fig


@pytest.mark.mpl_image_compare(tolerance=15)
def test_image_agreement(small):
    return small.plot.agreement("error", by="method", reference="baseline", subset=EEG, unit="subject").fig
