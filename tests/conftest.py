import matplotlib

# Headless backend for every test -- must run before anything imports pyplot.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest


@pytest.fixture(autouse=True)
def _close_figures():
    """Every figure a test draws is closed after it (matplotlib warns past 20 open figures)."""
    yield
    plt.close("all")


@pytest.fixture(autouse=True)
def _default_plot_style():
    """Tests start from the default plot style, whatever an earlier test set."""
    from synaptome.plot.style import STYLE

    before = dict(STYLE)
    yield
    STYLE.clear()
    STYLE.update(before)
