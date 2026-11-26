import matplotlib as mpl
import pytest

import synaptome as syn
from synaptome import datasets
from synaptome.plot import colors, set_style, style
from synaptome.plot.style import STYLE

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")


def test_colour_is_the_position_among_every_level():
    cycle = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
    every = ["alternative", "baseline", "proposed"]
    assert colors(every, every) == dict(zip(every, cycle[:3], strict=True))
    assert colors(["proposed"], every) == {"proposed": cycle[2]}  # not the first colour
    assert colors(["new"], every)["new"] == cycle[3]


def test_palettes():
    assert colors(["a", "b"], palette={"a": "red"})["a"] == "red"
    assert colors(["a", "b"], palette=["k", "w"]) == {"a": "k", "b": "w"}
    assert colors(["a", "b", "c"], palette=["k"])["c"] == "k"  # cycled
    assert len(set(map(str, colors(["a", "b"], palette="viridis").values()))) == 2
    with pytest.raises(ValueError, match="`palette` has no colours"):
        colors(["a"], palette=[])


def test_colours_are_stable_across_figures_and_subsets():
    study = datasets.method_comparison(n_sources=10)
    full = study.plot.box("error", x="method", unit="subject", subset={"sensors": "eeg"})
    part = study.plot.box(
        "error", x="method", unit="subject", subset={"sensors": "eeg", "method": ["baseline", "proposed"]}
    )
    face = {
        m: tuple(b.get_facecolor()) for m, b in zip(full.data["method"], full.artists["boxes"], strict=True)
    }
    for m, b in zip(part.data["method"], part.artists["boxes"], strict=True):
        assert tuple(b.get_facecolor()) == face[m]


def test_set_style_and_the_context_manager():
    study = datasets.case_control(n_per_group=5)
    with style(fontsize=7, palette=["k", "r"]):
        assert STYLE == {"fontsize": 7, "palette": ["k", "r"]}
        p = study.plot.box("score", x="group")
        assert p.ax.xaxis.label.get_fontsize() == 7
        assert mpl.colors.to_hex(p.artists["boxes"][1].get_facecolor()) == "#ff0000"
    assert STYLE == {"fontsize": None, "palette": None}
    set_style(fontsize=9)
    assert STYLE["fontsize"] == 9
    assert syn.plot.set_style is set_style
    with pytest.raises(ValueError, match="`fontsize` must be a positive number"):
        set_style(fontsize=0)
