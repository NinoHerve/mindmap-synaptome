"""
`Plot`: what every `study.plot` method returns: the axes, the numbers drawn and the artists by layer. It
unpacks as `fig, ax`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["Plot"]


class Plot:
    """
    A drawn figure, with the numbers it shows.

    Unpacks as `fig, ax = study.plot.box(...)`.

    Attributes
    ----------
    ax: matplotlib.axes.Axes
    fig: matplotlib.figure.Figure
    kind: str
        Which view this is (`"box"`, `"ecdf"`, ...).
    data: pd.DataFrame | None
        The summary drawn: e.g. one row per group with `n`, `center`, `low`, `high` (and the box statistics
        on a box plot). `data.attrs` records `center`, `interval`, `confidence` and what was pooled.
    points: pd.DataFrame | None
        The values drawn (after `subset`, `reduce` and the `unit` collapse).
    artists: dict
        Matplotlib artists by layer (`"boxes"`, `"points"`, `"centers"`, `"intervals"`, `"lines"`, ...), to
        restyle after the fact.
    """

    def __init__(
        self,
        ax: Axes,
        kind: str,
        data: pd.DataFrame | None = None,
        points: pd.DataFrame | None = None,
        artists: dict[str, Any] | None = None,
    ) -> None:
        self.ax = ax
        self.kind = kind
        self.data = data
        self.points = points
        self.artists = artists or {}

    @property
    def fig(self) -> Figure:
        """The figure holding the axes."""
        return self.ax.figure

    def __iter__(self):
        yield self.fig
        yield self.ax

    def __repr__(self) -> str:
        layers = ", ".join(k for k, v in self.artists.items() if v)
        rows = 0 if self.data is None else len(self.data)
        return f"Plot(kind={self.kind!r}, rows={rows}, layers=[{layers}])"
