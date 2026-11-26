"""
Matplotlib renderers: they turn the numbers `_data.py` computed into artists, and compute nothing (box
statistics included: `ax.bxp` draws precomputed ones). Every renderer takes the target `Axes`, the
colours already resolved and one `*_kws` dict per layer, merged over the defaults here and passed to
exactly one matplotlib call, so an unknown key fails in matplotlib itself. Ported from mindmap
(`metric/_draw.py`).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import matplotlib.collections
import matplotlib.font_manager
import matplotlib.pyplot as plt
import matplotlib.text
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

from .style import FILL_ALPHA, INK, LINE_COLOR, STYLE, text_size

__all__ = [
    "KINDS",
    "agreement",
    "categorical",
    "ecdf_lines",
    "finish",
    "get_ax",
    "histogram",
    "identity_line",
    "kde",
    "legend_handles",
    "lines",
    "merge",
    "rotate_ticks",
    "scatter",
    "tick_labels",
    "with_alpha",
]

KINDS = ("box", "violin", "bar", "point", "strip")

# The center marker / interval error bar per kind; None colours mean "the group's colour".
_CENTER_STYLE = {
    "box": {"marker": "D", "markersize": 6, "markerfacecolor": "white", "markeredgecolor": INK, "color": INK},
    "violin": {"marker": "_", "markersize": 18, "markeredgewidth": 2.5, "color": INK},
    "strip": {"marker": "_", "markersize": 18, "markeredgewidth": 2.5, "color": INK},
    "point": {"marker": "o", "markersize": 7, "color": None},
    "bar": {"marker": "none", "color": INK},
}
_INTERVAL_STYLE = {
    "box": {"ecolor": INK, "elinewidth": 1.5, "capsize": 3},
    "violin": {"ecolor": INK, "elinewidth": 1.5, "capsize": 0},
    "strip": {"ecolor": INK, "elinewidth": 1.5, "capsize": 0},
    "point": {"ecolor": None, "elinewidth": 1.5, "capsize": 3},
    "bar": {"ecolor": INK, "elinewidth": 1.2, "capsize": 3},
}


def get_ax(ax: Any = None) -> Any:
    """`ax`, or the single `Axes` of a new figure."""
    if ax is None:
        _, ax = plt.subplots()
    return ax


def _canonical_names() -> dict:
    names = {}
    for cls in (matplotlib.collections.Collection, Line2D, Patch, matplotlib.text.Text):
        for canonical, aliases in getattr(cls, "_alias_map", {}).items():
            for alias in aliases:
                names.setdefault(alias, canonical)
    return names


_CANONICAL = _canonical_names()


def merge(defaults: Mapping, *overrides: Mapping | None) -> dict:
    """`defaults` updated by each `*_kws` in turn; a key replaces earlier matplotlib aliases of it (`lw`)."""
    out = dict(defaults)
    for kws in overrides:
        for key, value in (kws or {}).items():
            canonical = _CANONICAL.get(key, key)
            for old in [k for k in out if k != key and _CANONICAL.get(k, k) == canonical]:
                del out[old]
            out[key] = value
    return out


def with_alpha(color: Any, alpha: float) -> tuple:
    """`color` as RGBA with its alpha replaced."""
    r, g, b, _ = to_rgba(color)
    return (r, g, b, alpha)


def tick_labels(ax, positions: Sequence[float], names: Sequence[str]) -> None:
    """Category ticks at `positions`, labelled `names`."""
    ax.set_xticks(list(positions))
    ax.set_xticklabels([str(n) for n in names])


def _ticks_overlap(ax, pad: float = 2.0) -> bool:
    renderer = ax.figure.canvas.get_renderer()
    boxes = sorted(
        (t.get_window_extent(renderer) for t in ax.get_xticklabels() if t.get_visible() and t.get_text()),
        key=lambda b: b.x0,
    )
    return any(left.x1 + pad > right.x0 for left, right in itertools.pairwise(boxes))


def rotate_ticks(ax, rotate: Any = "auto") -> None:
    """Rotates the x tick labels: `"auto"` by 45 degrees only when they would overlap; True 45; an angle."""
    if rotate == "auto":
        rotate = 45 if _ticks_overlap(ax) else 0
    elif isinstance(rotate, (bool, np.bool_)):
        rotate = 45 if rotate else 0
    elif not isinstance(rotate, (int, float, np.integer, np.floating)) or not np.isfinite(rotate):
        raise ValueError(f"`rotate_ticks` must be 'auto', a bool or an angle in degrees, got {rotate!r}.")
    if rotate:
        plt.setp(ax.get_xticklabels(), rotation=rotate, ha="right", rotation_mode="anchor")


def finish(
    ax,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    legend: Any = False,
    handles: Sequence | None = None,
    legend_title: str | None = None,
) -> None:
    """Axis labels, title, legend (`True`, `False` or `"outside"`) and the shared font size."""
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)
    size = STYLE["fontsize"]
    if size is not None:
        for text in (ax.xaxis.label, ax.yaxis.label, ax.title):
            text.set_fontsize(size)
        ax.tick_params(labelsize=size)
    if legend and handles:
        kws: dict[str, Any] = {"frameon": False, "title": legend_title}
        if size is not None:
            kws.update(fontsize=size, title_fontsize=size)
        if legend == "outside":
            kws.update(loc="upper left", bbox_to_anchor=(1.01, 1.0))
        ax.legend(handles=handles, **kws)


# ---------------------------------------------------------------------------
# Categorical: one x position per group (and hue level).
# ---------------------------------------------------------------------------


def categorical(
    ax,
    cells: list[dict],
    kind: str,
    colors: Mapping,
    fill_alpha: float | None = None,
    points: bool = False,
    seed: int = 0,
    center: bool = True,
    interval: bool = True,
    jitter: float = 0.25,
    box_kws: Mapping | None = None,
    violin_kws: Mapping | None = None,
    bar_kws: Mapping | None = None,
    points_kws: Mapping | None = None,
    center_kws: Mapping | None = None,
    interval_kws: Mapping | None = None,
) -> tuple[dict, float, float]:
    """
    One element per cell. `cells`: dicts with `pos`, `width`, `color_key`, `values` (the points), `center`,
    `low`, `high` (NaN when not drawn) and `box` (box statistics for `kind="box"`). Points are jittered by
    up to `jitter` of the width (0: on the position, e.g. to join a unit's points). Returns the artists by
    layer and the lowest / highest y drawn.
    """
    if kind not in KINDS:
        raise ValueError(f"kind={kind!r} isn't supported. Choose from {list(KINDS)}.")
    alpha = FILL_ALPHA.get(kind, 1.0) if fill_alpha is None else fill_alpha
    if not 0 <= alpha <= 1:
        raise ValueError(f"`fill_alpha` must be a number in [0, 1], got {fill_alpha!r}.")
    artists: dict[str, list] = {
        "boxes": [],
        "violins": [],
        "bars": [],
        "points": [],
        "centers": [],
        "intervals": [],
    }
    rng = np.random.default_rng(seed)
    cells = [c for c in cells if len(c["values"]) or np.isfinite(c["center"])]
    interval_kws = dict(interval_kws or {})
    if "color" in interval_kws and "ecolor" not in interval_kws:
        interval_kws["ecolor"] = interval_kws.pop("color")

    if kind == "box" and cells:
        box_kws = dict(box_kws or {})
        user_box = box_kws.pop("boxprops", {})
        defaults = {
            "medianprops": {"color": INK, "linewidth": 1.5},
            "whiskerprops": {"color": INK, "linewidth": 1.2},
            "capprops": {"color": INK, "linewidth": 1.2},
            "flierprops": {"marker": "o", "markersize": 3, "markerfacecolor": INK, "markeredgecolor": "none"},
            "showfliers": not points,
        }
        bp = ax.bxp(
            [c["box"] for c in cells],
            positions=[c["pos"] for c in cells],
            widths=[c["width"] for c in cells],
            patch_artist=True,
            manage_ticks=False,
            boxprops=merge({"edgecolor": INK, "linewidth": 1.2}, user_box),
            **merge(defaults, box_kws),
        )
        if "facecolor" not in user_box:
            for patch, c in zip(bp["boxes"], cells, strict=True):
                patch.set_facecolor(with_alpha(colors[c["color_key"]], alpha))
        artists["boxes"] = bp["boxes"]

    for c in cells:
        color, values, pos, width = (
            colors[c["color_key"]],
            np.asarray(c["values"], float),
            c["pos"],
            c["width"],
        )
        if kind == "violin" and len(values) and np.ptp(values) > 0:
            vp = ax.violinplot(
                [values], positions=[pos], widths=width, **merge({"showextrema": False}, violin_kws)
            )
            for body in vp["bodies"]:
                body.set_alpha(None)
                body.set_facecolor(with_alpha(color, alpha))
                body.set_edgecolor(color)
                body.set_zorder(1)
            artists["violins"].append(vp)
        elif kind == "bar":
            style = {"color": with_alpha(color, alpha), "edgecolor": color, "zorder": 1}
            artists["bars"].append(ax.bar(pos, c["center"], width, **merge(style, bar_kws)))
        if points or kind == "strip":
            shift = rng.uniform(-jitter * width, jitter * width, size=len(values))
            style = (
                {
                    "s": 18,
                    "color": color,
                    "alpha": 0.8,
                    "edgecolors": "white",
                    "linewidths": 0.6,
                    "zorder": 2.5,
                }
                if kind in ("strip", "point")
                else {"s": 10, "color": ".2", "alpha": 0.45, "linewidths": 0, "zorder": 2.5}
            )
            artists["points"].append(ax.scatter(pos + shift, values, **merge(style, points_kws)))
        if interval and np.isfinite(c["low"]) and np.isfinite(c["high"]):
            mid = c["center"] if np.isfinite(c["center"]) else (c["low"] + c["high"]) / 2
            style = merge(_INTERVAL_STYLE[kind], {"zorder": 3.5})
            if style["ecolor"] is None:
                style["ecolor"] = color
            artists["intervals"].append(
                ax.errorbar(
                    [pos],
                    [mid],
                    yerr=[[mid - c["low"]], [c["high"] - mid]],
                    fmt="none",
                    **merge(style, interval_kws),
                )
            )
        if center and np.isfinite(c["center"]) and (kind != "bar" or center_kws):
            style = merge(_CENTER_STYLE[kind], {"linestyle": "none", "zorder": 4})
            if style["color"] is None:
                style["color"] = color
            artists["centers"].extend(ax.plot([pos], [c["center"]], **merge(style, center_kws)))

    drawn = [v for c in cells for v in c["values"]]
    drawn += [c[k] for c in cells for k in ("center", "low", "high") if np.isfinite(c[k])]
    if kind == "bar":
        drawn.append(0.0)
    finite = np.asarray([v for v in drawn if np.isfinite(v)], dtype=float)
    bottom, top = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    return artists, bottom, top


def legend_handles(
    kind: str, levels: Sequence, colors: Mapping, names: Callable, fill_alpha: float | None = None
):
    """One legend entry per level, styled like the elements drawn."""
    alpha = FILL_ALPHA.get(kind, 1.0) if fill_alpha is None else fill_alpha
    if kind in ("point", "strip", "scatter", "line"):
        return [
            Line2D([0], [0], marker="o", linestyle="none", color=colors[v], label=names(v)) for v in levels
        ]
    return [
        Patch(facecolor=with_alpha(colors[v], alpha), edgecolor=colors[v], label=names(v)) for v in levels
    ]


# ---------------------------------------------------------------------------
# Lines, points and distributions.
# ---------------------------------------------------------------------------


def lines(
    ax,
    curves: Mapping,
    colors: Mapping,
    interval_style: str = "band",
    fill_alpha: float | None = None,
    line_kws: Mapping | None = None,
    interval_kws: Mapping | None = None,
) -> dict:
    """One line per curve (`{key: (xs, center, low, high, label)}`) with its interval as a band or bars."""
    if interval_style not in ("band", "bars"):
        raise ValueError(f"interval_style={interval_style!r} isn't supported. Choose 'band' or 'bars'.")
    alpha = FILL_ALPHA["band"] if fill_alpha is None else fill_alpha
    artists: dict[str, list] = {"lines": [], "intervals": []}
    for key, (xs, center, low, high, label) in curves.items():
        color = colors[key]
        (line,) = ax.plot(xs, center, **merge({"color": color, "linewidth": 1.8, "label": label}, line_kws))
        artists["lines"].append(line)
        ok = np.isfinite(low) & np.isfinite(high)
        if not ok.any():
            continue
        if interval_style == "band":
            style = {"color": color, "alpha": alpha, "linewidth": 0}
            artists["intervals"].append(
                ax.fill_between(xs, low, high, where=ok, **merge(style, interval_kws))
            )
        else:
            mid = np.where(np.isfinite(center), center, (low + high) / 2)
            style = {"ecolor": color, "elinewidth": 1.2, "capsize": 2}
            artists["intervals"].append(
                ax.errorbar(
                    np.asarray(xs)[ok],
                    mid[ok],
                    yerr=[(mid - low)[ok], (high - mid)[ok]],
                    fmt="none",
                    **merge(style, interval_kws),
                )
            )
    return artists


def raw_lines(ax, curves: Mapping, colors: Mapping, raw_kws: Mapping | None = None) -> list:
    """The unsmoothed center of each curve, thin and faint, under the smoothed one."""
    style = {"linewidth": 0.6, "alpha": 0.25, "label": "_nolegend_"}
    return [
        ax.plot(xs, center, **merge({**style, "color": colors[key]}, raw_kws))[0]
        for key, (xs, center, *_) in curves.items()
    ]


def scatter(ax, groups: Mapping, colors: Mapping, points_kws: Mapping | None = None) -> list:
    """One scatter per group: `{key: (xs, ys, label)}`."""
    return [
        ax.scatter(
            xs,
            ys,
            **merge(
                {"s": 18, "color": colors[key], "alpha": 0.8, "linewidths": 0, "label": label}, points_kws
            ),
        )
        for key, (xs, ys, label) in groups.items()
    ]


def identity_line(ax, line_kws: Mapping | None = None):
    """The y = x line across the drawn range (both axes set to it)."""
    low = min(ax.get_xlim()[0], ax.get_ylim()[0])
    high = max(ax.get_xlim()[1], ax.get_ylim()[1])
    style = {"color": LINE_COLOR, "linestyle": "--", "linewidth": 1, "zorder": 0, "label": "y = x"}
    (line,) = ax.plot([low, high], [low, high], **merge(style, line_kws))
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal", adjustable="box")
    return line


def kde(
    ax,
    groups: Mapping,
    colors: Mapping,
    fill_alpha: float | None = None,
    line_kws: Mapping | None = None,
    fill_kws: Mapping | None = None,
) -> dict:
    """
    A Gaussian kernel density per group (Scott bandwidth), filled, each normalized on its own. `groups`:
    `{key: (values, label)}`; a group with fewer than two distinct values is skipped.
    """
    alpha = FILL_ALPHA["kde"] if fill_alpha is None else fill_alpha
    artists: dict[str, list] = {"lines": [], "fills": []}
    for key, (values, label) in groups.items():
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        if v.size < 2 or np.ptp(v) == 0:
            continue
        density = gaussian_kde(v)
        bw = density.factor * np.std(v, ddof=1)
        grid = np.linspace(v.min() - 3 * bw, v.max() + 3 * bw, 256)
        y = density(grid)
        style = {"color": colors[key], "alpha": alpha, "linewidth": 0}
        artists["fills"].append(ax.fill_between(grid, y, **merge(style, fill_kws)))
        (line,) = ax.plot(
            grid, y, **merge({"color": colors[key], "linewidth": 1.5, "label": label}, line_kws)
        )
        artists["lines"].append(line)
    ax.set_ylim(bottom=0)
    return artists


def histogram(
    ax, groups: Mapping, colors: Mapping, fill_alpha: float | None = None, hist_kws: Mapping | None = None
):
    """Overlaid histograms on shared bin edges (`bins` in `hist_kws`, default `"auto"`)."""
    alpha = FILL_ALPHA["hist"] if fill_alpha is None else fill_alpha
    hist_kws = dict(hist_kws or {})
    pooled = (
        np.concatenate([np.asarray(v, dtype=float) for v, _ in groups.values()]) if groups else np.array([])
    )
    pooled = pooled[np.isfinite(pooled)]
    edges = np.histogram_bin_edges(pooled, bins=hist_kws.pop("bins", "auto"))
    artists = []
    for key, (values, label) in groups.items():
        v = np.asarray(values, dtype=float)
        style = {
            "bins": edges,
            "histtype": "stepfilled",
            "facecolor": with_alpha(colors[key], alpha),
            "edgecolor": colors[key],
            "linewidth": 1.2,
            "label": label,
        }
        artists.append(ax.hist(v[np.isfinite(v)], **merge(style, hist_kws)))
    return artists, edges


def ecdf_lines(
    ax, curves: Mapping, colors: Mapping, line_kws: Mapping | None = None, thin: bool = False
) -> list:
    """Step curves `{key: (xs, ys, label)}`; `thin` draws faint per-unit curves."""
    style = {"linewidth": 0.6, "alpha": 0.3, "label": "_nolegend_"} if thin else {"linewidth": 1.8}
    out = []
    for key, (xs, ys, label) in curves.items():
        kws = merge(
            {**style, "color": colors[key], "where": "post"}, {} if thin else {"label": label}, line_kws
        )
        out.extend(ax.step(xs, ys, **kws))
    return out


def agreement(
    ax,
    groups: Mapping,
    summaries: Mapping,
    colors: Mapping,
    points_kws: Mapping | None = None,
    line_kws: Mapping | None = None,
) -> dict:
    """
    Bland-Altman: per competitor, its points (`{key: (means, differences, label)}`), a solid line at the
    bias and dashed lines at the limits of agreement (`summaries[key]`: `bias`, `low`, `high`).
    """
    artists: dict[str, list] = {"points": scatter(ax, groups, colors, points_kws), "bias": [], "limits": []}
    for key, s in summaries.items():
        color = colors[key]
        artists["bias"].append(
            ax.axhline(s["bias"], **merge({"color": color, "linewidth": 1.4, "zorder": 1}, line_kws))
        )
        for bound in ("low", "high"):
            if np.isfinite(s[bound]):
                style = {"color": color, "linewidth": 1, "linestyle": "--", "zorder": 1}
                artists["limits"].append(ax.axhline(s[bound], **merge(style, line_kws)))
    artists["zero"] = ax.axhline(0, color=LINE_COLOR, linewidth=0.8, linestyle=":", zorder=0)
    return artists


# ---------------------------------------------------------------------------
# Result views.
# ---------------------------------------------------------------------------


def brackets(ax, specs: Sequence, top: float, bottom: float, bracket_kws=None, text_kws=None) -> list:
    """
    Elbow brackets stacked above `top`, narrowest lowest, one tier each: `specs` is a list of
    `(x0, x1, text)`. Tiers clear one line of text at the axes' current size; the y-limit is raised to
    fit them.
    """
    specs = sorted(specs, key=lambda s: abs(s[1] - s[0]))
    base = top - min(bottom, ax.get_ylim()[0])
    base = base if base > 0 else (abs(top) or 1.0)
    margin = 0.06 * base
    if any(text for _, _, text in specs):
        size = matplotlib.font_manager.FontProperties(
            size=(text_kws or {}).get("fontsize", text_size(None))
        ).get_size_in_points()
        share = 1.3 * size * ax.figure.dpi / 72 / max(ax.bbox.height, 1.0)
        free = 1 - share * (len(specs) + 1.5)
        if free > 0.3:
            margin = max(margin, share * base / free)
    artists = []
    for tier, (x0, x1, text) in enumerate(specs):
        y = top + margin * (1 + tier)
        x0, x1 = sorted((x0, x1))
        drop = 0.3 * 0.06 * base
        (line,) = ax.plot(
            [x0, x0, x1, x1],
            [y - drop, y, y, y - drop],
            **merge({"color": "black", "linewidth": 1}, bracket_kws),
        )
        label = ax.text(
            (x0 + x1) / 2,
            y,
            text,
            **merge({"ha": "center", "va": "bottom", "fontsize": text_size(None)}, text_kws),
        )
        artists.append((line, label))
    if specs:
        ax.set_ylim(top=top + margin * (len(specs) + 1.5))
    return artists


def corner_text(ax, text: str, text_kws=None):
    """A note in the upper-left corner of the axes (an omnibus verdict)."""
    style = {"ha": "left", "va": "top", "fontsize": text_size(9, 1), "color": INK, "transform": ax.transAxes}
    return ax.text(0.02, 0.98, text, **merge(style, text_kws))


def connect_units(ax, lines_xy: Sequence, line_kws=None) -> list:
    """One thin grey line per unit through its points: `lines_xy` is a list of `(xs, ys)`."""
    style = {"color": LINE_COLOR, "linewidth": 0.7, "alpha": 0.45, "zorder": 2}
    return [ax.plot(xs, ys, **merge(style, line_kws))[0] for xs, ys in lines_xy]


def forest(
    ax, rows: Sequence[Mapping], colors: Mapping, null: float, log: bool, center_kws=None, interval_kws=None
):
    """
    Horizontal forest: one row per entry (`y`, `center`, `low`, `high`, `color_key`), top to bottom, with a
    vertical line at `null` (no effect); a log x-axis for ratios.
    """
    artists: dict[str, list] = {"centers": [], "intervals": []}
    ax.axvline(null, color=LINE_COLOR, linewidth=1, zorder=0)
    for r in rows:
        color = colors[r["color_key"]]
        if np.isfinite(r["low"]) and np.isfinite(r["high"]):
            style = {"color": color, "linewidth": 1.6, "zorder": 2}
            artists["intervals"].append(ax.hlines(r["y"], r["low"], r["high"], **merge(style, interval_kws)))
        if np.isfinite(r["center"]):
            style = {"marker": "s", "markersize": 6, "color": color, "linestyle": "none", "zorder": 3}
            artists["centers"].extend(ax.plot([r["center"]], [r["y"]], **merge(style, center_kws)))
    if log:
        ax.set_xscale("log")
    ax.set_yticks([r["y"] for r in rows])
    ax.set_yticklabels([r["label"] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    return artists


def cluster_bars(ax, bars: Sequence[Mapping], cluster_kws=None) -> list:
    """Thick horizontal bars marking clusters: `bars` is a list of `(y, start, stop, color)` dicts."""
    return [
        ax.hlines(
            b["y"],
            b["start"],
            b["stop"],
            **merge({"color": b["color"], "linewidth": 5, "capstyle": "butt"}, cluster_kws),
        )
        for b in bars
    ]


def qq(ax, groups: Mapping, colors: Mapping, points_kws=None) -> dict:
    """
    Normal Q-Q plot: per group, its standardized sorted values against the normal quantiles at
    `(i - 0.5) / n`, and the identity line. `groups`: `{key: (values, label)}`.
    """
    from scipy.stats import norm

    out = {}
    for key, (values, label) in groups.items():
        v = np.sort(np.asarray(values, dtype=float)[np.isfinite(np.asarray(values, dtype=float))])
        if v.size < 2 or np.std(v, ddof=1) == 0:
            continue
        z = (v - v.mean()) / v.std(ddof=1)
        theory = norm.ppf((np.arange(1, v.size + 1) - 0.5) / v.size)
        out[key] = (theory, z, label)
    artists = {"points": scatter(ax, out, colors, points_kws)}
    lim = max([np.abs(np.r_[t, z]).max() for t, z, _ in out.values()] + [1.0]) * 1.05
    artists["identity"] = ax.plot(
        [-lim, lim], [-lim, lim], color=LINE_COLOR, linestyle="--", linewidth=1, zorder=0
    )[0]
    return artists
