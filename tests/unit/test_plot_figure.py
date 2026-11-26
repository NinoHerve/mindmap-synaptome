import matplotlib.pyplot as plt
import pandas as pd

from synaptome.plot import Plot


def test_unpacks_as_fig_and_ax():
    fig, ax = plt.subplots()
    p = Plot(ax, "box", data=pd.DataFrame({"n": [1, 2]}), artists={"boxes": [1], "points": []})
    f, a = p
    assert f is fig and a is ax and p.fig is fig
    assert repr(p) == "Plot(kind='box', rows=2, layers=[boxes])"
    assert Plot(ax, "line").artists == {} and Plot(ax, "line").data is None
