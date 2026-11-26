"""
Plot style: one font size for every figure, and a stable level -> colour mapping, so a group keeps its
colour from one figure to the next (DESIGN.md 10).
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import matplotlib as mpl
from matplotlib.colors import ListedColormap

__all__ = ["CHANCE_COLOR", "FILL_ALPHA", "INK", "LINE_COLOR", "STYLE", "colors", "set_style", "style"]

#: Dark ink for centers, intervals and brackets; neutral grey for reference lines; light grey for bands.
INK = "#222222"
LINE_COLOR = "#898781"
CHANCE_COLOR = "#c3c2b7"

#: Default fill opacity per element.
FILL_ALPHA = {"box": 1.0, "violin": 0.45, "bar": 0.8, "band": 0.2, "kde": 0.35, "hist": 0.45}

#: The style shared by every view: `fontsize` (None keeps matplotlib's rcParams) and a default `palette`.
STYLE: dict[str, Any] = {"fontsize": None, "palette": None}


def set_style(fontsize: float | None = None, palette: Any = None) -> None:
    """
    Sets the style of every later figure.

    Parameters
    ----------
    fontsize: float, optional
        One size for labels, ticks, titles, legends and annotations; None keeps matplotlib's rcParams.

    palette: dict | list | str, optional
        Default colours: `{level: colour}`, a list (cycled), or a matplotlib colormap name; None uses the
        active `axes.prop_cycle`, so `plt.style.use(...)` themes apply.
    """
    if fontsize is not None and (
        isinstance(fontsize, bool) or not isinstance(fontsize, (int, float)) or fontsize <= 0
    ):
        raise ValueError(f"`fontsize` must be a positive number, got {fontsize!r}.")
    STYLE.update(fontsize=fontsize, palette=palette)


@contextlib.contextmanager
def style(fontsize: float | None = None, palette: Any = None) -> Iterator[None]:
    """`set_style` for the figures drawn inside a `with` block; the previous style comes back after it."""
    before = dict(STYLE)
    set_style(fontsize, palette)
    try:
        yield
    finally:
        STYLE.clear()
        STYLE.update(before)


def text_size(default: float, step: float = 0) -> float:
    """An annotation's font size: `default`, or the shared font size minus `step`."""
    base = STYLE["fontsize"]
    return default if base is None else max(base - step, 1)


def _cycle(levels: Sequence, palette: Any) -> dict:
    levels = list(levels)
    if isinstance(palette, Mapping):
        rest = _cycle([v for v in levels if v not in palette], None)
        return {v: palette[v] if v in palette else rest[v] for v in levels}
    if palette is None:
        cycle = mpl.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"])
    elif isinstance(palette, str):
        if palette in mpl.colormaps:
            cmap = mpl.colormaps[palette]
            if isinstance(cmap, ListedColormap) and cmap.N <= 20:
                cycle = list(cmap.colors)
            else:
                cycle = [cmap((i + 0.5) / max(len(levels), 1)) for i in range(len(levels))]
        else:
            try:
                import seaborn as sns
            except ImportError:
                raise ValueError(f"palette={palette!r} isn't a matplotlib colormap.") from None
            cycle = sns.color_palette(palette, n_colors=max(len(levels), 1))
    else:
        cycle = list(palette)
    if not cycle:
        raise ValueError("`palette` has no colours.")
    return {v: cycle[i % len(cycle)] for i, v in enumerate(levels)}


def colors(levels: Sequence, all_levels: Sequence | None = None, palette: Any = None) -> dict:
    """
    `{level: colour}` for the `levels` drawn. The colour of a level is its position among `all_levels`
    (every level of the variable in the study), not among those drawn, so it stays the same from one
    figure to the next, whatever subset is plotted.

    Parameters
    ----------
    levels: sequence
        The levels drawn.
    all_levels: sequence, optional
        Every level, in their stable order; default: `levels`.
    palette: dict | list | str, optional
        Default: the style's palette (`set_style`), else the active colour cycle.
    """
    palette = STYLE["palette"] if palette is None else palette
    order = list(all_levels) if all_levels is not None else list(levels)
    order += [v for v in levels if v not in order]
    mapping = _cycle(order, palette)
    return {v: mapping[v] for v in levels}
