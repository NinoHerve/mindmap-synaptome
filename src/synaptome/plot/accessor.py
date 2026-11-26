"""
`study.plot`: data views, by variable name, and result views, by result (DESIGN.md 10; result views are
in `synaptome.plot.results`).

Every view takes the same names for the same things:

- **Variables**: the variable plotted, then `x` (categories or coordinates on the x-axis) and `hue` (a
  second grouping, coloured). Both may be a dimension of the variable, a unit level, or a variable at its
  level or above (joined). `subset` filters as in questions; `reduce` reduces first, as in `to_df`.
- **Pooling**: dimensions and levels not used are pooled: every value is drawn. `unit="subject"`
  collapses to one value per subject (per cell) first, with `unit_reduce` (`"mean"` or `"median"`). A
  pooled figure says so in its default title; `Plot.data.attrs["pooled"]` records it.
- **Summaries**: `center` (`"mean"`, `"median"`, `"proportion"`), `interval` (`"iqr"`, `"sd"`, `"sem"`,
  `"ci"`: the estimator's own interval, at `confidence`).
- **Text and colours**: `labels={level: name}`, `xlabel`, `ylabel`, `title` (`""` for none), `legend`
  (None: automatic, True, False, `"outside"`), `rotate_ticks`; `palette` (dict, list, colormap name);
  colours are stable across figures (`synaptome.plot.style.colors`), `fill_alpha`.
- **Layers**: one `*_kws` dict per layer, passed to one matplotlib call; `ax=` draws into your axes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from . import _data, _draw
from .figure import Plot
from .style import colors as level_colors

if TYPE_CHECKING:
    from ..study import Study

__all__ = ["PlotAccessor"]


def _namer(labels: Mapping | None) -> Callable[[Any], str]:
    labels = dict(labels or {})
    return lambda v: str(labels.get(v, v))


def draw_categorical(
    ax,
    kind: str,
    frame: pd.DataFrame,
    x: str,
    hue: str | None,
    x_levels: Sequence,
    hue_levels: Sequence,
    colors: Mapping,
    center: str | None,
    interval: str | None,
    confidence: float,
    points: bool,
    fill_alpha: float | None,
    seed: int,
    names: Callable,
    kws: Mapping,
    overrides: Mapping | None = None,
    jitter: float = 0.25,
):
    """
    The categorical core shared by data and result views: one element per `x` (and `hue`) level of `frame`
    (column `value`), with ticks. `overrides={x level: {"center": .., "low": .., "high": ..}}` replaces the
    summary drawn (e.g. a test's own estimate).

    Returns
    -------
    (artists, rows, table, positions, bottom, top)
        `rows`: the summary drawn per cell with its `position`; `positions`: `{(x, hue): position}`;
        `bottom` / `top`: the lowest / highest y drawn.
    """
    by = [x] + ([hue] if hue else [])
    table = _data.summary_table(frame, by, center, interval, confidence, box=kind == "box")
    slot = 0.8 / len(hue_levels)
    rows = {tuple(r[c] for c in by): r for r in table.to_dict("records")}
    for xv, values in (overrides or {}).items():
        if (xv,) in rows:
            rows[(xv,)].update(values)
    draw_center = center is not None or any("center" in v for v in (overrides or {}).values())
    draw_interval = interval is not None or any("low" in v for v in (overrides or {}).values())
    cells, ordered, positions = [], [], {}
    for i, xv in enumerate(x_levels):
        for j, hv in enumerate(hue_levels):
            key = (xv,) if hue is None else (xv, hv)
            if key not in rows:
                continue
            pos = i + (j - (len(hue_levels) - 1) / 2) * slot
            mask = frame[x] == xv if hue is None else (frame[x] == xv) & (frame[hue] == hv)
            row = rows[key]
            positions[(xv, hv)] = pos
            ordered.append({**row, "position": pos})
            values = frame.loc[mask, "value"].to_numpy(dtype=float)
            cells.append(
                {
                    "pos": pos,
                    "width": slot * 0.75,
                    "color_key": xv if hue is None else hv,
                    "values": values,
                    "center": row["center"],
                    "low": row["low"],
                    "high": row["high"],
                    "box": _data.box_summary(values) if kind == "box" else None,
                }
            )
    artists, bottom, top = _draw.categorical(
        ax,
        cells,
        kind,
        colors,
        fill_alpha=fill_alpha,
        points=points,
        seed=seed,
        center=draw_center,
        interval=draw_interval,
        jitter=jitter,
        **kws,
    )
    _draw.tick_labels(ax, range(len(x_levels)), [names(v) for v in x_levels])
    ax.set_xlim(-0.5, len(x_levels) - 0.5)
    return artists, ordered, table, positions, bottom, top


class PlotAccessor:
    """`study.plot`: one method per view, each returning a `Plot` (see the module docstring)."""

    def __init__(self, study: Study) -> None:
        self._study = study

    # -- shared --------------------------------------------------------------------------------

    def _view(self, variable, columns, subset, reduce, unit, unit_reduce) -> _data.View:
        return _data.view_frame(self._study, variable, columns, subset, reduce, unit, unit_reduce)

    @staticmethod
    def _title(view: _data.View, title: str | None) -> str | None:
        if title is None:
            return view.describe() if view.is_pooled else None
        return title or None

    def _colors(self, view: _data.View, column: str | None, drawn: Sequence, palette: Any) -> dict:
        if column is None:
            return level_colors([None], palette=palette)
        return level_colors(drawn, view.all_levels.get(column), palette)

    # -- categorical ---------------------------------------------------------------------------

    def _categorical(
        self,
        kind,
        variable,
        x,
        hue,
        subset,
        reduce,
        unit,
        unit_reduce,
        order,
        hue_order,
        center,
        interval,
        confidence,
        points,
        labels,
        palette,
        fill_alpha,
        xlabel,
        ylabel,
        title,
        legend,
        seed,
        ax,
        rotate_ticks,
        kws,
    ) -> Plot:
        if x is None:
            raise ValueError(
                f"plot.{kind}() needs `x`, the dimension or variable whose levels go on the x-axis."
            )
        if kind in ("bar", "point") and center is None:
            raise ValueError(
                f"A {kind}'s position is its center: pass center='mean', 'median' or 'proportion'."
            )
        _data.check_summary(center, interval, confidence)
        view = self._view(variable, [x, hue], subset, reduce, unit, unit_reduce)
        frame, names = view.frame, _namer(labels)
        x_levels = _data.levels(frame[x], order, view.all_levels.get(x))
        hue_levels = _data.levels(frame[hue], hue_order, view.all_levels.get(hue)) if hue else [None]
        colors = self._colors(view, hue or x, hue_levels if hue else x_levels, palette)
        ax = _draw.get_ax(ax)
        artists, ordered, table, _, _, _ = draw_categorical(
            ax, kind, frame, x, hue, x_levels, hue_levels, colors, center, interval, confidence, points,
            fill_alpha, seed, names, kws,
        )  # fmt: skip
        handles = _draw.legend_handles(kind, hue_levels, colors, names, fill_alpha) if hue else None
        _draw.finish(
            ax,
            x if xlabel is None else xlabel,
            variable if ylabel is None else ylabel,
            self._title(view, title),
            legend=(hue is not None) if legend is None else legend,
            handles=handles,
            legend_title=hue,
        )
        _draw.rotate_ticks(ax, rotate_ticks)
        data = pd.DataFrame(ordered)
        data.attrs.update(table.attrs, pooled=view.pooled)
        return Plot(ax, kind, data=data, points=frame, artists=artists)

    def box(
        self,
        variable: str,
        x: str,
        hue: str | None = None,
        *,
        subset: Mapping | None = None,
        reduce: Mapping | None = None,
        unit: str | None = None,
        unit_reduce: str = "mean",
        order: Sequence | None = None,
        hue_order: Sequence | None = None,
        center: str | None = None,
        interval: str | None = None,
        confidence: float = 0.95,
        points: bool = True,
        labels: Mapping | None = None,
        palette: Any = None,
        fill_alpha: float | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        title: str | None = None,
        legend: Any = None,
        seed: int = 0,
        ax: Any = None,
        rotate_ticks: Any = "auto",
        box_kws: Mapping | None = None,
        points_kws: Mapping | None = None,
        center_kws: Mapping | None = None,
        interval_kws: Mapping | None = None,
    ) -> Plot:
        """
        Box plot of `variable` per `x` level: median, quartiles and 1.5 IQR whiskers, with the values on
        top (`points=False` hides them and draws the outliers). `center` / `interval` add a marker with an
        error bar, e.g. `center="mean", interval="ci"`. See the module docstring for the common arguments.

        Returns
        -------
        Plot
            `data`: one row per group (and hue): `n`, `center`, `low`, `high`, the box statistics
            (`median`, `q1`, `q3`, `whislo`, `whishi`) and `position`.
        """
        kws = dict(box_kws=box_kws, points_kws=points_kws, center_kws=center_kws, interval_kws=interval_kws)
        return self._categorical(
            "box", variable, x, hue, subset, reduce, unit, unit_reduce, order, hue_order, center, interval,
            confidence, points, labels, palette, fill_alpha, xlabel, ylabel, title, legend, seed, ax,
            rotate_ticks, kws,
        )  # fmt: skip

    def violin(
        self,
        variable: str,
        x: str,
        hue: str | None = None,
        *,
        subset: Mapping | None = None,
        reduce: Mapping | None = None,
        unit: str | None = None,
        unit_reduce: str = "mean",
        order: Sequence | None = None,
        hue_order: Sequence | None = None,
        center: str | None = "median",
        interval: str | None = "iqr",
        confidence: float = 0.95,
        points: bool = False,
        labels: Mapping | None = None,
        palette: Any = None,
        fill_alpha: float | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        title: str | None = None,
        legend: Any = None,
        seed: int = 0,
        ax: Any = None,
        rotate_ticks: Any = "auto",
        violin_kws: Mapping | None = None,
        points_kws: Mapping | None = None,
        center_kws: Mapping | None = None,
        interval_kws: Mapping | None = None,
    ) -> Plot:
        """
        Violin plot of `variable` per `x` level, with the median and IQR inside by default. Pooled values
        (e.g. every source of every subject) make one violin per group. Same arguments as `box`.
        """
        kws = dict(
            violin_kws=violin_kws, points_kws=points_kws, center_kws=center_kws, interval_kws=interval_kws
        )
        return self._categorical(
            "violin", variable, x, hue, subset, reduce, unit, unit_reduce, order, hue_order, center, interval,
            confidence, points, labels, palette, fill_alpha, xlabel, ylabel, title, legend, seed, ax,
            rotate_ticks, kws,
        )  # fmt: skip

    def bar(
        self,
        variable: str,
        x: str,
        hue: str | None = None,
        *,
        subset: Mapping | None = None,
        reduce: Mapping | None = None,
        unit: str | None = None,
        unit_reduce: str = "mean",
        order: Sequence | None = None,
        hue_order: Sequence | None = None,
        center: str = "mean",
        interval: str | None = "ci",
        confidence: float = 0.95,
        points: bool = False,
        labels: Mapping | None = None,
        palette: Any = None,
        fill_alpha: float | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        title: str | None = None,
        legend: Any = None,
        seed: int = 0,
        ax: Any = None,
        rotate_ticks: Any = "auto",
        bar_kws: Mapping | None = None,
        points_kws: Mapping | None = None,
        interval_kws: Mapping | None = None,
    ) -> Plot:
        """Bar chart: the bar is `center` (default mean), the error bar `interval` (default 95% CI)."""
        kws = dict(bar_kws=bar_kws, points_kws=points_kws, interval_kws=interval_kws)
        return self._categorical(
            "bar", variable, x, hue, subset, reduce, unit, unit_reduce, order, hue_order, center, interval,
            confidence, points, labels, palette, fill_alpha, xlabel, ylabel, title, legend, seed, ax,
            rotate_ticks, kws,
        )  # fmt: skip

    def point(
        self,
        variable: str,
        x: str,
        hue: str | None = None,
        *,
        subset: Mapping | None = None,
        reduce: Mapping | None = None,
        unit: str | None = None,
        unit_reduce: str = "mean",
        order: Sequence | None = None,
        hue_order: Sequence | None = None,
        center: str = "mean",
        interval: str | None = "ci",
        confidence: float = 0.95,
        points: bool = False,
        labels: Mapping | None = None,
        palette: Any = None,
        fill_alpha: float | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        title: str | None = None,
        legend: Any = None,
        seed: int = 0,
        ax: Any = None,
        rotate_ticks: Any = "auto",
        points_kws: Mapping | None = None,
        center_kws: Mapping | None = None,
        interval_kws: Mapping | None = None,
    ) -> Plot:
        """A marker at `center` (default mean) with an `interval` error bar (default 95% CI) per group."""
        kws = dict(points_kws=points_kws, center_kws=center_kws, interval_kws=interval_kws)
        return self._categorical(
            "point", variable, x, hue, subset, reduce, unit, unit_reduce, order, hue_order, center, interval,
            confidence, points, labels, palette, fill_alpha, xlabel, ylabel, title, legend, seed, ax,
            rotate_ticks, kws,
        )  # fmt: skip

    def strip(
        self,
        variable: str,
        x: str,
        hue: str | None = None,
        *,
        subset: Mapping | None = None,
        reduce: Mapping | None = None,
        unit: str | None = None,
        unit_reduce: str = "mean",
        order: Sequence | None = None,
        hue_order: Sequence | None = None,
        center: str | None = "median",
        interval: str | None = None,
        confidence: float = 0.95,
        labels: Mapping | None = None,
        palette: Any = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        title: str | None = None,
        legend: Any = None,
        seed: int = 0,
        ax: Any = None,
        rotate_ticks: Any = "auto",
        points_kws: Mapping | None = None,
        center_kws: Mapping | None = None,
        interval_kws: Mapping | None = None,
    ) -> Plot:
        """Every value as a jittered point per group, with a line at `center` (default median)."""
        kws = dict(points_kws=points_kws, center_kws=center_kws, interval_kws=interval_kws)
        return self._categorical(
            "strip", variable, x, hue, subset, reduce, unit, unit_reduce, order, hue_order, center, interval,
            confidence, True, labels, palette, None, xlabel, ylabel, title, legend, seed, ax,
            rotate_ticks, kws,
        )  # fmt: skip

    # -- along a coordinate ---------------------------------------------------------------------

    def line(
        self,
        variable: str,
        x: str,
        hue: str | None = None,
        *,
        subset: Mapping | None = None,
        reduce: Mapping | None = None,
        unit: str | None = None,
        unit_reduce: str = "mean",
        order: Sequence | None = None,
        hue_order: Sequence | None = None,
        center: str = "mean",
        interval: str | None = "ci",
        confidence: float = 0.95,
        interval_style: str = "band",
        smooth: float | None = None,
        raw: bool | None = None,
        labels: Mapping | None = None,
        palette: Any = None,
        fill_alpha: float | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        title: str | None = None,
        legend: Any = None,
        ax: Any = None,
        line_kws: Mapping | None = None,
        interval_kws: Mapping | None = None,
        raw_kws: Mapping | None = None,
    ) -> Plot:
        """
        `center` of `variable` against coordinate `x`, one line per `hue` level, with `interval` as a band
        (`interval_style="bars"` for error bars). Default: mean and 95% CI, across `unit` when given.

        !!! note "Technical details"
            A numeric `x` is drawn at its values; any other as evenly spaced categories. `smooth` (numeric
            `x` only) is for display: a centered moving average `smooth` wide in x units of the center and
            of each interval bound, applied after the summary; the unsmoothed center is drawn faintly
            underneath (`raw=False` hides it), and `Plot.data` keeps both.

        Returns
        -------
        Plot
            `data`: one row per hue level and `x`: `n`, `center`, `low`, `high` (and `*_smooth`).
        """
        if center is None:
            raise ValueError(
                "A line is drawn through its center: pass center='mean', 'median' or 'proportion'."
            )
        _data.check_summary(center, interval, confidence)
        if smooth is None and raw is not None:
            raise ValueError("`raw` draws the unsmoothed curve under a smoothed one: it needs `smooth`.")
        if smooth is not None and (
            isinstance(smooth, (bool, np.bool_))
            or not np.isscalar(smooth)
            or not np.isfinite(smooth)
            or smooth <= 0
        ):
            raise ValueError(f"`smooth` must be a positive window width in x units, got {smooth!r}.")
        view = self._view(variable, [x, hue], subset, reduce, unit, unit_reduce)
        frame, names = view.frame, _namer(labels)
        numeric = pd.api.types.is_numeric_dtype(frame[x])
        if smooth is not None and not numeric:
            raise ValueError(
                f"`smooth` is a window in x units: it needs a numeric `x`, but {x!r} is categorical."
            )
        x_levels = _data.levels(frame[x], order, view.all_levels.get(x))
        if order is None and numeric:
            x_levels = sorted(x_levels)
        hue_levels = _data.levels(frame[hue], hue_order, view.all_levels.get(hue)) if hue else [None]
        by = ([hue] if hue else []) + [x]
        table = _data.summary_table(frame, by, center, interval, confidence)
        colors = self._colors(view, hue, hue_levels, palette)
        xs = np.asarray(x_levels, dtype=float) if numeric else np.arange(len(x_levels), dtype=float)
        curves = {}
        for hv in hue_levels:
            sub = table if hue is None else table[table[hue] == hv]
            sub = sub.set_index(x).reindex(x_levels)
            curves[hv] = (
                xs,
                sub["center"].to_numpy(dtype=float),
                sub["low"].to_numpy(dtype=float),
                sub["high"].to_numpy(dtype=float),
                names(hv) if hue else variable,
            )
        ax = _draw.get_ax(ax)
        raw_artists = None
        if smooth is not None:
            if raw is None or raw:
                raw_artists = _draw.raw_lines(ax, curves, colors, raw_kws)
            curves = {
                hv: (cx, *(_data.moving_average(cx, v, smooth) for v in (mid, low, high)), label)
                for hv, (cx, mid, low, high, label) in curves.items()
            }
            smoothed = pd.concat(
                [
                    pd.DataFrame(
                        {
                            **({hue: hv} if hue else {}),
                            x: x_levels,
                            "center_smooth": cv[1],
                            "low_smooth": cv[2],
                            "high_smooth": cv[3],
                        }
                    )
                    for hv, cv in curves.items()
                ],
                ignore_index=True,
            )
            attrs = dict(table.attrs)
            table = table.merge(smoothed, on=by, how="left")
            table.attrs.update(attrs, smooth=smooth)
        artists = _draw.lines(ax, curves, colors, interval_style, fill_alpha, line_kws, interval_kws)
        if raw_artists is not None:
            artists["raw"] = raw_artists
        if not numeric:
            _draw.tick_labels(ax, xs, [names(v) for v in x_levels])
            _draw.rotate_ticks(ax, "auto")
        _draw.finish(
            ax,
            x if xlabel is None else xlabel,
            variable if ylabel is None else ylabel,
            self._title(view, title),
            legend=(hue is not None) if legend is None else legend,
            handles=artists["lines"],
            legend_title=hue,
        )
        table.attrs["pooled"] = view.pooled
        return Plot(ax, "line", data=table, points=frame, artists=artists)

    def scatter(
        self,
        variable: str,
        x: str,
        hue: str | None = None,
        *,
        pair: tuple[Any, Any] | None = None,
        identity: bool = False,
        subset: Mapping | None = None,
        reduce: Mapping | None = None,
        unit: str | None = None,
        unit_reduce: str = "mean",
        hue_order: Sequence | None = None,
        labels: Mapping | None = None,
        palette: Any = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        title: str | None = None,
        legend: Any = None,
        ax: Any = None,
        points_kws: Mapping | None = None,
        line_kws: Mapping | None = None,
    ) -> Plot:
        """
        Every value of `variable` against coordinate `x`, one colour per `hue` level. With `pair=(a, b)`,
        `x` is a factor and each point is one unit (and remaining coordinate): its value at `x=a`
        horizontally, at `x=b` vertically, e.g. a method against the reference. `identity=True` adds the
        y = x line and equal axes.

        Returns
        -------
        Plot
            `points`: the values drawn (with `pair`: columns `a` and `b`, matched).
        """
        names = _namer(labels)
        view = self._view(variable, [x, hue], subset, reduce, unit, unit_reduce)
        ax = _draw.get_ax(ax)
        if pair is not None:
            if hue is not None:
                raise ValueError("`pair` draws one factor's two levels against each other: drop `hue`.")
            a, b = pair
            matched = _data.pair_frame(view, self._study, x, a, b)
            colors = self._colors(view, x, [b], palette)
            groups = {b: (matched[a].to_numpy(float), matched[b].to_numpy(float), names(b))}
            artists = {"points": _draw.scatter(ax, groups, colors, points_kws)}
            if identity:
                artists["identity"] = _draw.identity_line(ax, line_kws)
            _draw.finish(
                ax,
                f"{variable} ({names(a)})" if xlabel is None else xlabel,
                f"{variable} ({names(b)})" if ylabel is None else ylabel,
                self._title(view, title),
            )
            data = pd.DataFrame([{"a": a, "b": b, "n": len(matched)}])
            data.attrs["pooled"] = view.pooled
            return Plot(ax, "scatter", data=data, points=matched, artists=artists)
        frame = view.frame
        hue_levels = _data.levels(frame[hue], hue_order, view.all_levels.get(hue)) if hue else [None]
        colors = self._colors(view, hue, hue_levels, palette)
        numeric = pd.api.types.is_numeric_dtype(frame[x])
        x_levels = None if numeric else _data.levels(frame[x], None, view.all_levels.get(x))
        groups = {}
        for hv in hue_levels:
            sub = frame if hue is None else frame[frame[hue] == hv]
            xs = (
                sub[x].to_numpy(float)
                if numeric
                else sub[x].map({v: i for i, v in enumerate(x_levels)}).to_numpy(float)
            )
            groups[hv] = (xs, sub["value"].to_numpy(float), names(hv) if hue else variable)
        artists = {"points": _draw.scatter(ax, groups, colors, points_kws)}
        if identity:
            artists["identity"] = _draw.identity_line(ax, line_kws)
        if not numeric:
            _draw.tick_labels(ax, range(len(x_levels)), [names(v) for v in x_levels])
        _draw.finish(
            ax,
            x if xlabel is None else xlabel,
            variable if ylabel is None else ylabel,
            self._title(view, title),
            legend=(hue is not None) if legend is None else legend,
            handles=artists["points"],
            legend_title=hue,
        )
        return Plot(ax, "scatter", data=None, points=frame, artists=artists)

    # -- distributions ---------------------------------------------------------------------------

    def _groups(self, view, hue, hue_order, names, variable):
        frame = view.frame
        hue_levels = _data.levels(frame[hue], hue_order, view.all_levels.get(hue)) if hue else [None]
        groups = {
            hv: (
                (frame if hue is None else frame[frame[hue] == hv])["value"].to_numpy(float),
                names(hv) if hue else variable,
            )
            for hv in hue_levels
        }
        return hue_levels, groups

    def distribution(
        self,
        variable: str,
        hue: str | None = None,
        *,
        subset: Mapping | None = None,
        reduce: Mapping | None = None,
        unit: str | None = None,
        unit_reduce: str = "mean",
        hue_order: Sequence | None = None,
        labels: Mapping | None = None,
        palette: Any = None,
        fill_alpha: float | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        title: str | None = None,
        legend: Any = None,
        ax: Any = None,
        line_kws: Mapping | None = None,
        fill_kws: Mapping | None = None,
    ) -> Plot:
        """
        Kernel density of `variable` (x-axis), one filled curve per `hue` level, each normalized on its own
        so shapes compare whatever the group sizes.
        """
        names = _namer(labels)
        view = self._view(variable, [hue], subset, reduce, unit, unit_reduce)
        hue_levels, groups = self._groups(view, hue, hue_order, names, variable)
        ax = _draw.get_ax(ax)
        colors = self._colors(view, hue, hue_levels, palette)
        artists = _draw.kde(ax, groups, colors, fill_alpha, line_kws, fill_kws)
        _draw.finish(
            ax,
            variable if xlabel is None else xlabel,
            "density" if ylabel is None else ylabel,
            self._title(view, title),
            legend=(hue is not None) if legend is None else legend,
            handles=artists["lines"],
            legend_title=hue,
        )
        return Plot(ax, "distribution", data=None, points=view.frame, artists=artists)

    def histogram(
        self,
        variable: str,
        hue: str | None = None,
        *,
        subset: Mapping | None = None,
        reduce: Mapping | None = None,
        unit: str | None = None,
        unit_reduce: str = "mean",
        hue_order: Sequence | None = None,
        labels: Mapping | None = None,
        palette: Any = None,
        fill_alpha: float | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        title: str | None = None,
        legend: Any = None,
        ax: Any = None,
        hist_kws: Mapping | None = None,
    ) -> Plot:
        """
        Histogram of `variable`, one translucent layer per `hue` level on shared bins
        (`hist_kws={"bins": ...}`, default `"auto"`).
        """
        names = _namer(labels)
        view = self._view(variable, [hue], subset, reduce, unit, unit_reduce)
        hue_levels, groups = self._groups(view, hue, hue_order, names, variable)
        ax = _draw.get_ax(ax)
        colors = self._colors(view, hue, hue_levels, palette)
        hists, edges = _draw.histogram(ax, groups, colors, fill_alpha, hist_kws)
        _draw.finish(
            ax,
            variable if xlabel is None else xlabel,
            "count" if ylabel is None else ylabel,
            self._title(view, title),
            legend=(hue is not None) if legend is None else legend,
            handles=[h[2][0] for h in hists if len(h[2])],
            legend_title=hue,
        )
        rows = [
            {**({hue: hv} if hue else {}), "bin_low": lo, "bin_high": hi, "count": int(c)}
            for hv, h in zip(hue_levels, hists, strict=True)
            for lo, hi, c in zip(edges[:-1], edges[1:], h[0], strict=True)
        ]
        data = pd.DataFrame(rows)
        data.attrs["pooled"] = view.pooled
        return Plot(ax, "histogram", data=data, points=view.frame, artists={"bars": hists})

    def ecdf(
        self,
        variable: str,
        hue: str | None = None,
        *,
        per_unit: str | None = None,
        subset: Mapping | None = None,
        reduce: Mapping | None = None,
        unit: str | None = None,
        unit_reduce: str = "mean",
        hue_order: Sequence | None = None,
        labels: Mapping | None = None,
        palette: Any = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        title: str | None = None,
        legend: Any = None,
        ax: Any = None,
        line_kws: Mapping | None = None,
        unit_kws: Mapping | None = None,
    ) -> Plot:
        """
        Empirical cumulative distribution of `variable`: for each value, the share of values at or below it,
        one curve per `hue` level. It shows, e.g., for which share of sources a method's error is below the
        baseline's. `per_unit="subject"` draws one faint curve per subject and, bold, the median of the
        subjects' curves (each subject counts once, whatever its number of values).

        Returns
        -------
        Plot
            `data`: the curves drawn (`x`, `share`, and `hue` and `curve`: `"pooled"`, `"median"` or a unit).
        """
        names = _namer(labels)
        view = self._view(variable, [hue], subset, reduce, unit, unit_reduce)
        frame = view.frame
        hue_levels, _ = self._groups(view, hue, hue_order, names, variable)
        colors = self._colors(view, hue, hue_levels, palette)
        ax = _draw.get_ax(ax)
        rows, artists = [], {"lines": [], "units": []}
        if per_unit is not None:
            if per_unit not in self._study.units:
                raise ValueError(f"per_unit={per_unit!r} isn't a level of the study.")
            keys = self._study.units.key_columns(per_unit)
            if not all(k in frame.columns for k in keys):
                raise ValueError(
                    f"per_unit={per_unit!r} isn't at or above the level of {variable!r} ({view.level!r})."
                )
        for hv in hue_levels:
            sub = frame if hue is None else frame[frame[hue] == hv]
            label = names(hv) if hue else variable
            if per_unit is None:
                xs, ys = _data.ecdf(sub["value"])
                curves = {"pooled": (xs, ys)}
            else:
                samples = {
                    key[0] if len(keys) == 1 else key: g["value"].to_numpy(float)
                    for key, g in sub.groupby(keys, observed=True)
                }
                for key, values in samples.items():
                    ux, uy = _data.ecdf(values)
                    artists["units"].extend(
                        _draw.ecdf_lines(ax, {hv: (ux, uy, None)}, colors, unit_kws, thin=True)
                    )
                    rows.append(
                        pd.DataFrame(
                            {**({hue: hv} if hue else {}), "curve": [key] * ux.size, "x": ux, "share": uy}
                        )
                    )
                xs, ys = _data.ecdf_median(list(samples.values()))
                curves = {"median": (xs, ys)}
            for name, (cx, cy) in curves.items():
                artists["lines"].extend(_draw.ecdf_lines(ax, {hv: (cx, cy, label)}, colors, line_kws))
                rows.append(pd.DataFrame({**({hue: hv} if hue else {}), "curve": name, "x": cx, "share": cy}))
        ax.set_ylim(0, 1.02)
        _draw.finish(
            ax,
            variable if xlabel is None else xlabel,
            ("share of values" if per_unit is None else f"share of values (median of {per_unit}s)")
            if ylabel is None
            else ylabel,
            self._title(view, title),
            legend=(hue is not None) if legend is None else legend,
            handles=artists["lines"],
            legend_title=hue,
        )
        data = pd.concat(rows, ignore_index=True)
        data.attrs["pooled"] = view.pooled
        return Plot(ax, "ecdf", data=data, points=frame, artists=artists)

    def agreement(
        self,
        variable: str,
        by: str,
        reference: Any,
        *,
        competitor: Any = None,
        subset: Mapping | None = None,
        reduce: Mapping | None = None,
        unit: str | None = None,
        unit_reduce: str = "mean",
        limits: float = 1.96,
        labels: Mapping | None = None,
        palette: Any = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        title: str | None = None,
        legend: Any = None,
        ax: Any = None,
        points_kws: Mapping | None = None,
        line_kws: Mapping | None = None,
    ) -> Plot:
        """
        Bland-Altman agreement of each level of `by` with `reference`: one point per matched pair (unit and
        remaining coordinates), the mean of the two values horizontally, their difference (competitor -
        reference) vertically; a solid line at the bias (mean difference) and dashed lines at the limits of
        agreement, `bias -/+ limits * SD` (95% by default). `competitor=` keeps one level.

        Returns
        -------
        Plot
            `data`: one row per competitor: `n`, `bias`, `sd`, `low`, `high`. `points`: the pairs with
            `mean` and `difference`.
        """
        names = _namer(labels)
        view = self._view(variable, [by], subset, reduce, unit, unit_reduce)
        present = _data.levels(view.frame[by], None, view.all_levels.get(by))
        if reference not in present:
            raise ValueError(f"reference={reference!r} isn't a level of {by!r} here ({present}).")
        competitors = [competitor] if competitor is not None else [v for v in present if v != reference]
        groups, summaries, points, rows = {}, {}, [], []
        for c in competitors:
            pairs = _data.pair_frame(view, self._study, by, reference, c)
            pts, summary = _data.agreement(pairs, reference, c, limits)
            groups[c] = (pts["mean"].to_numpy(float), pts["difference"].to_numpy(float), names(c))
            summaries[c] = summary
            points.append(
                pts.rename(columns={reference: "reference_value", c: "competitor_value"}).assign(competitor=c)
            )
            rows.append(summary)
        colors = self._colors(view, by, competitors, palette)
        ax = _draw.get_ax(ax)
        artists = _draw.agreement(ax, groups, summaries, colors, points_kws, line_kws)
        _draw.finish(
            ax,
            f"mean of {variable}" if xlabel is None else xlabel,
            f"difference ({names(c) if len(competitors) == 1 else 'method'} {chr(8722)} {names(reference)})"
            if ylabel is None
            else ylabel,
            self._title(view, title),
            legend=(len(competitors) > 1) if legend is None else legend,
            handles=artists["points"],
            legend_title=by,
        )
        data = pd.DataFrame(rows)
        data.attrs.update(pooled=view.pooled, limits=limits)
        return Plot(ax, "agreement", data=data, points=pd.concat(points, ignore_index=True), artists=artists)

    # -- result views (see `synaptome.plot.results`) ---------------------------------------------

    def comparison(self, result, kind: str = "auto", reference: Any = None, **kwargs: Any) -> Plot:
        """A test result as its groups, with brackets on significant pairs (`results.comparison`)."""
        from . import results

        return results.comparison(self._study, result, kind, reference, **kwargs)

    def differences(self, result, reference: Any = None, **kwargs: Any) -> Plot:
        """The per-unit differences, draws or difference curves behind a test (`results.differences`)."""
        from . import results

        return results.differences(self._study, result, reference, **kwargs)

    def along(self, result, **kwargs: Any) -> Plot:
        """A cluster test as curves with its significant clusters (`synaptome.plot.results.along`)."""
        from . import results

        return results.along(self._study, result, **kwargs)

    def estimate(self, results_, effect_size: str | None = None, **kwargs: Any) -> Plot:
        """Estimates with their intervals; a forest for pairs or several results (`results.estimate`)."""
        from . import results

        return results.estimate(self._study, results_, effect_size, **kwargs)

    def normality(self, result, kind: str = "distribution", **kwargs: Any) -> Plot:
        """A normality test as densities, histograms or Q-Q plots (`synaptome.plot.results.normality`)."""
        from . import results

        return results.normality(self._study, result, kind, **kwargs)

    def omnibus(self, result, kind: str = "box", **kwargs: Any) -> Plot:
        """An omnibus test as all its groups, with its verdict (`synaptome.plot.results.omnibus`)."""
        from . import results

        return results.omnibus(self._study, result, kind, **kwargs)
