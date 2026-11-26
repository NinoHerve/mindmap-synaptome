"""
Result views (DESIGN.md 10): figures of test and estimate results. Each view first rebuilds the result's
question on the study and compares the data fingerprint: a result whose data changed is refused, so a figure
always shows the data that was tested. Then it draws `question.data` and the result's own numbers.

Reach them as `study.plot.comparison(r)`, `.differences(r)`, `.along(r)`, `.estimate(r)`, `.normality(r)`,
`.omnibus(r)`, or `r.plot()`, which picks the usual view for the result type.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .. import engine
from ..results import (
    ClusterResult,
    DescribeResult,
    EstimateResult,
    NormalityResult,
    OmnibusResult,
    PairwiseResult,
)
from ..results.base import Result
from ..results.estimate import _flip
from ..results.format import _STATISTICS, _TEST_NAMES, LABELS, MINUS, format_p
from . import _data, _draw
from .accessor import draw_categorical
from .figure import Plot
from .style import colors as level_colors

if TYPE_CHECKING:
    from ..questions import Question
    from ..study import Study

__all__ = ["along", "comparison", "differences", "estimate", "normality", "omnibus", "plot_result"]

_TEST_CENTER = {
    "wilcoxon": "median",
    "mannwhitneyu": "median",
    "paired_ttest": "mean",
    "ttest_ess": "mean",
    "ttest": "mean",
    "welch": "mean",
    "mcnemar": "proportion",
    "friedman": "median",
    "kruskal": "median",
    "rm_anova": "mean",
    "anova": "mean",
}
_ESTIMATOR_CENTER = {"mean_diff": "mean", "hodges_lehmann": "median", "prop_diff": "proportion"}
_DIFFERENCE_EFFECTS = ("hodges_lehmann", "mean_diff", "prop_diff")


# ---------------------------------------------------------------------------
# Shared.
# ---------------------------------------------------------------------------


def _check(study: Study, result: Any, kinds: tuple[type, ...], view: str) -> Question:
    """The result's question rebuilt on `study`, refused when the data it read changed."""
    if not isinstance(result, kinds):
        names = " or ".join(k.__name__ for k in kinds)
        got = type(result).__name__
        raise TypeError(f"plot.{view}() draws a {names}, got {got}. Try result.plot() for its usual figure.")
    try:
        question = study.question(result.question_spec)
    except (KeyError, ValueError) as err:
        raise ValueError(f"This result's question can't be asked on this study: {err}") from None
    if question.data_key != result.data_key:
        raise ValueError(
            f"This result is out of date: the data its question reads changed since it was computed "
            f"({result.computed_at:%Y-%m-%d %H:%M} UTC), so a figure would show other data than the one "
            "tested. "
            "Ask the question again (study.question(result.question_spec)) and recompute the result."
        )
    return question


def _namer(labels: Mapping | None) -> Callable[[Any], str]:
    labels = dict(labels or {})
    return lambda v: str(labels.get(v, v))


def _all_levels(study: Study, question: Question, by: str) -> list:
    """Every level of `by` in the study, in the stable order data views use (colours match)."""
    if by in study.variables:
        var = study.variables[by]
        if var.categories:
            return list(var.categories)
        column = study.to_df(by)[by]
    else:
        column = study.to_df(question.outcome)[by]
    return _data._stable_levels(study, by, column)


def _frame(question: Question) -> pd.DataFrame:
    frame = question.data.rename(columns={question.outcome: "value"})
    if pd.api.types.is_bool_dtype(frame["value"]):
        frame["value"] = frame["value"].astype(float)
    return frame


def _reference(result, reference, groups) -> Any:
    """The group brackets start from: given, the question's, or the one group common to every pair."""
    if reference is not None:
        if reference not in groups:
            raise ValueError(f"reference={reference!r} isn't a group of this result ({list(groups)}).")
        return reference
    if result.question_spec.get("reference") is not None:
        return result.question_spec["reference"]
    pairs = list(zip(result.table["a"], result.table["b"], strict=True)) if "a" in result.table else []
    if len(pairs) == 1:
        return pairs[0][0]
    common = set(pairs[0]) if pairs else set()
    for pair in pairs[1:]:
        common &= set(pair)
    return next(iter(common)) if len(common) == 1 else None


def _effect_names(result) -> list[str]:
    names = list(result.method.get("effect_sizes", {}))
    if result.method.get("test") == "bootstrap":
        names.insert(0, result.method["estimator"])
    return names


def _turn(row_a, reference, higher_is_better) -> bool:
    return (row_a != reference) != (not higher_is_better)


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------


def comparison(
    study: Study,
    result: PairwiseResult,
    kind: str = "auto",
    reference: Any = None,
    *,
    center: str | None = "auto",
    interval: str | None = "auto",
    confidence: float = 0.95,
    points: bool | str = "auto",
    connect: bool | None = None,
    annotate: Any = ("stars",),
    effect_size: str | None = None,
    show_ns: bool = False,
    order: Sequence | None = None,
    labels: Mapping | None = None,
    palette: Any = None,
    fill_alpha: float | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    seed: int = 0,
    ax: Any = None,
    rotate_ticks: Any = "auto",
    box_kws: Mapping | None = None,
    violin_kws: Mapping | None = None,
    bar_kws: Mapping | None = None,
    points_kws: Mapping | None = None,
    center_kws: Mapping | None = None,
    interval_kws: Mapping | None = None,
    line_kws: Mapping | None = None,
    bracket_kws: Mapping | None = None,
    text_kws: Mapping | None = None,
) -> Plot:
    """
    A test result as its groups, with a bracket from the reference to each competitor it differs from.

    !!! note "Technical details"
        The values drawn are the question's data, the units the test compared. Brackets follow the
        result's own verdict (`significant`, after its correction); `show_ns=True` brackets the other pairs
        too. Bracket text is `annotate`, joined on one line: `"stars"`, `"p"` (corrected, APA), `"effect"`
        (`effect_size`, default the result's first), any of the result's effect-size names, `"n"`,
        `"n_eff"`, and for a paired result `"counts"` (units where the reference is better / tied / worse)
        and `"winrate"` (share better minus one half). Effect sizes are oriented like `result.vs()`:
        positive means the reference is better.

    Parameters
    ----------
    kind: str, optional
        `"box"`, `"violin"`, `"bar"`, `"point"` or `"strip"`. Default `"auto"`: a box (a bar of proportions
        for McNemar).
    reference: optional
        The group brackets start from; default the question's, or the one group common to every pair.
    center, interval: str, optional
        Default `"auto"`: none on a box (it shows median and quartiles); otherwise the center that goes
        with the test (median for rank tests, mean for t-tests, proportion for McNemar) and its CI.
    points: bool, optional
        The units' values; default shown on box, violin and strip.
    connect: bool, optional
        Join each unit's values across groups with a thin line; default: when the comparison is paired.

    Returns
    -------
    Plot
        `data`: one row per group (`n`, `center`, `low`, `high`, ...) and `annotation`, the bracket text of
        each competitor.
    """
    question = _check(study, result, (PairwiseResult,), "comparison")
    design, method = question.design, result.method
    test = method["test"]
    if kind == "auto":
        kind = "bar" if test == "mcnemar" else "box"
    matched = _TEST_CENTER.get(test) or _ESTIMATOR_CENTER.get(method.get("estimator"), "median")
    if center == "auto":
        center = None if kind == "box" else matched
    if interval == "auto":
        interval = None if center is None else "ci"
    if points == "auto":
        points = kind in ("box", "violin", "strip")
    paired = bool(design.paired)
    connect = paired and points if connect is None else connect
    if connect and not paired:
        raise ValueError("`connect` joins a unit's values across groups: it needs a paired comparison.")
    effects = _effect_names(result)
    annotate = _data.check_annotate(annotate, effects, paired)
    if effect_size is not None and effect_size not in effects:
        raise ValueError(f"effect_size={effect_size!r} isn't in this result (it reports {effects}).")
    effect_size = effect_size or (effects[0] if effects else None)

    by, names = design.by, _namer(labels)
    involved = set(result.table["a"]) | set(result.table["b"])
    frame = _frame(question)
    frame = frame[frame[by].isin(involved)]
    groups = _data.levels(frame[by], order, [g for g in design.groups if g in involved])
    reference = _reference(result, reference, groups)
    colors = level_colors(groups, _all_levels(study, question, by), palette)
    ax = _draw.get_ax(ax)
    kws = dict(
        box_kws=box_kws, violin_kws=violin_kws, bar_kws=bar_kws, points_kws=points_kws,
        center_kws=center_kws, interval_kws=interval_kws,
    )  # fmt: skip
    kws = {k: v for k, v in kws.items() if k in _KIND_KWS[kind]}
    artists, rows, table, positions, bottom, top = draw_categorical(
        ax, kind, frame, by, None, groups, [None], colors, center, interval, confidence, points, fill_alpha,
        seed, names, kws, jitter=0.0 if connect else 0.25,
    )  # fmt: skip
    if connect:
        keys = list(question._resolved_once().unit_keys)
        wide = frame.pivot_table(index=keys, columns=by, values="value", aggfunc="first", observed=True)
        wide = wide[[g for g in groups if g in wide.columns]]
        xs = np.array([positions[(g, None)] for g in wide.columns])
        lines = [(xs[np.isfinite(r)], r[np.isfinite(r)]) for r in wide.to_numpy(dtype=float)]
        artists["units"] = _draw.connect_units(ax, [ln for ln in lines if ln[0].size > 1], line_kws)

    higher = result.question_spec.get("higher_is_better", True)
    specs, texts = [], {}
    if reference is not None:
        oriented = result.vs(reference)
        for row in oriented.to_dict("records"):
            competitor = row["competitor"]
            if competitor not in groups:
                continue
            diffs = None
            if paired and set(annotate) & {"counts", "winrate"}:
                a, b = _stored_pair(result, reference, competitor)
                diffs = _data.oriented_differences(question.pair_data(a, b), a, b, reference, higher)
            text = "  ".join(_data.annotation_lines(annotate, row, effect_size, diffs))
            texts[competitor] = text
            if row["significant"] or show_ns:
                shown = text if row["significant"] or "stars" not in annotate else "ns"
                specs.append((positions[(reference, None)], positions[(competitor, None)], shown))
    else:
        for row in result.table.to_dict("records"):
            if row["a"] not in groups or row["b"] not in groups:
                continue
            text = "  ".join(_data.annotation_lines(annotate, row, effect_size))
            texts[f"{row['a']} {MINUS} {row['b']}"] = text
            if row["significant"] or show_ns:
                specs.append((positions[(row["a"], None)], positions[(row["b"], None)], text))
    artists["brackets"] = _draw.brackets(ax, specs, top, bottom, bracket_kws, text_kws)
    _draw.finish(
        ax,
        by if xlabel is None else xlabel,
        question.outcome if ylabel is None else ylabel,
        result.title if title is None else (title or None),
    )
    _draw.rotate_ticks(ax, rotate_ticks)
    data = pd.DataFrame(rows)
    data["annotation"] = data[by].map(texts) if reference is not None else None
    data.attrs.update(table.attrs, reference=reference, annotations=texts)
    return Plot(ax, "comparison", data=data, points=frame, artists=artists)


_KIND_KWS = {
    "box": ("box_kws", "points_kws", "center_kws", "interval_kws"),
    "violin": ("violin_kws", "points_kws", "center_kws", "interval_kws"),
    "bar": ("bar_kws", "points_kws", "center_kws", "interval_kws"),
    "point": ("points_kws", "center_kws", "interval_kws"),
    "strip": ("points_kws", "center_kws", "interval_kws"),
}


def _stored_pair(result, x, y) -> tuple[Any, Any]:
    """The pair `(x, y)` in the order the result stores it (`a - b`)."""
    for a, b in zip(result.table["a"], result.table["b"], strict=True):
        if {a, b} == {x, y}:
            return a, b
    raise ValueError(f"({x!r}, {y!r}) isn't a pair of this result.")


# ---------------------------------------------------------------------------
# differences
# ---------------------------------------------------------------------------


def differences(
    study: Study,
    result: PairwiseResult | ClusterResult,
    reference: Any = None,
    *,
    kind: str = "auto",
    annotate: Any = ("stars", "effect"),
    labels: Mapping | None = None,
    palette: Any = None,
    fill_alpha: float | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    seed: int = 0,
    ax: Any = None,
    rotate_ticks: Any = "auto",
    violin_kws: Mapping | None = None,
    points_kws: Mapping | None = None,
    center_kws: Mapping | None = None,
    interval_kws: Mapping | None = None,
    line_kws: Mapping | None = None,
    text_kws: Mapping | None = None,
    cluster_kws: Mapping | None = None,
) -> Plot:
    """
    What a paired test compared: the per-unit differences, reference minus each competitor, oriented so
    that positive means the reference is better (`higher_is_better`).

    - Paired `PairwiseResult`: one column per competitor (points, or a violin from 30 units), with the
      test's own estimate and CI (Hodges-Lehmann for Wilcoxon, mean difference for t-tests) when it has
      one, else the median; a line at no difference and, dashed, at the oriented `offset`.
    - Bootstrap `PairwiseResult` (paired or not): the draws of its estimator, as a violin, with its estimate
      and interval.
    - `ClusterResult`: one difference curve per competitor along the coordinate (mean and t CI of the
      differences when paired; difference of means and Welch CI otherwise), with a bar under the curves at
      each significant cluster.

    Independent non-bootstrap results are refused: their units have no differences.

    Returns
    -------
    Plot
        `data`: one row per competitor (or per competitor and coordinate) with `center`, `low`, `high`.
    """
    if isinstance(result, ClusterResult):
        return _difference_curves(
            study,
            result,
            reference,
            labels,
            palette,
            fill_alpha,
            xlabel,
            ylabel,
            title,
            ax,
            line_kws,
            cluster_kws,
        )
    question = _check(study, result, (PairwiseResult, ClusterResult), "differences")
    design, method = question.design, result.method
    bootstrap = method["test"] == "bootstrap"
    if not design.paired and not bootstrap:
        raise ValueError(
            "differences() draws per-unit differences, but this comparison is independent (no unit is in "
            "both groups). Use plot.comparison(result), or a bootstrap test to draw its draws."
        )
    groups = list(dict.fromkeys([*result.table["a"], *result.table["b"]]))
    reference = _reference(result, reference, groups)
    if reference is None:
        raise ValueError(
            "differences() needs a reference: pass reference=..., or ask the question with reference=."
        )
    higher = result.question_spec.get("higher_is_better", True)
    effects = _effect_names(result)
    annotate = _data.check_annotate(annotate, effects, bool(design.paired))
    effect = (
        method["estimator"] if bootstrap else next((e for e in effects if e in _DIFFERENCE_EFFECTS), None)
    )
    oriented = result.vs(reference).set_index("competitor")
    names = _namer(labels)
    rows, overrides, diffs_by = [], {}, {}
    null = 0.0
    for competitor in oriented.index:
        a, b = _stored_pair(result, reference, competitor)
        if bootstrap:
            flip = _flip_kind(method["estimator"])
            values = result.draws(a, b)["value"].to_numpy(dtype=float)
            if _turn(a, reference, higher):
                values = np.array([_flip(v, flip) for v in values])
            null = _data.NULLS.get(method["estimator"], 0.0)
        else:
            values = _data.oriented_differences(question.pair_data(a, b), a, b, reference, higher)
        diffs_by[competitor] = values
        rows.append(pd.DataFrame({"competitor": competitor, "value": values}))
        row = oriented.loc[competitor]
        if effect is not None and f"{effect}_ci_low" in row.index:
            overrides[competitor] = {
                "center": row[effect],
                "low": row[f"{effect}_ci_low"],
                "high": row[f"{effect}_ci_high"],
            }
    frame = pd.concat(rows, ignore_index=True)
    competitors = list(oriented.index)
    if kind == "auto":
        kind = "violin" if bootstrap or frame.groupby("competitor").size().max() >= 30 else "strip"
    colors = level_colors(competitors, _all_levels(study, question, design.by), palette)
    ax = _draw.get_ax(ax)
    ax.axhline(null, color=_draw.LINE_COLOR, linewidth=1, zorder=0)
    offset = oriented["offset"].iloc[0] if "offset" in oriented else None
    if offset is not None and not bootstrap and offset != 0:
        ax.axhline(offset, color=_draw.LINE_COLOR, linewidth=1, linestyle="--", zorder=0)
    kws = dict(points_kws=points_kws, center_kws=center_kws, interval_kws=interval_kws)
    if kind == "violin":
        kws["violin_kws"] = violin_kws
    center = None if overrides else "median"
    artists, cells, _, positions, bottom, top = draw_categorical(
        ax, kind, frame, "competitor", None, competitors, [None], colors, center, None, 0.95, kind == "strip",
        fill_alpha, seed, names, kws, overrides=overrides,
    )  # fmt: skip
    texts = {
        c: "  ".join(
            _data.annotation_lines(
                annotate, oriented.loc[c].to_dict(), effect, None if bootstrap else diffs_by[c]
            )
        )
        for c in competitors
    }
    span = (top - bottom) or 1.0
    artists["text"] = [
        ax.text(
            positions[(c, None)], top + 0.04 * span, t,
            **_draw.merge({"ha": "center", "va": "bottom", "fontsize": _draw.text_size(9, 1)}, text_kws),
        )
        for c, t in texts.items()
        if t
    ]  # fmt: skip
    ax.set_ylim(top=top + 0.14 * span)
    quantity = LABELS.get(method["estimator"], method["estimator"]) if bootstrap else question.outcome
    _draw.finish(
        ax,
        f"{names(reference)} vs" if xlabel is None else xlabel,
        f"{quantity}: {names(reference)} {MINUS} competitor" + ("" if higher else " (lower is better)")
        if ylabel is None
        else ylabel,
        result.title if title is None else (title or None),
    )
    _draw.rotate_ticks(ax, rotate_ticks)
    data = pd.DataFrame(cells)
    data["annotation"] = data["competitor"].map(texts)
    data.attrs.update(reference=reference, effect=effect, bootstrap=bootstrap)
    return Plot(ax, "differences", data=data, points=frame, artists=artists)


def _flip_kind(estimator: str) -> str:
    from ..estimates import get as get_estimator

    return get_estimator(estimator).flip


def _difference_curves(
    study, result, reference, labels, palette, fill_alpha, xlabel, ylabel, title, ax, line_kws, cluster_kws
) -> Plot:
    question = _check(study, result, (ClusterResult,), "differences")
    design = question.design
    along, names = design.along, _namer(labels)
    groups = list(dict.fromkeys([*result.verdict()["a"], *result.verdict()["b"]]))
    reference = _reference(result, reference, groups)
    if reference is None:
        raise ValueError(
            "differences() needs a reference: pass reference=..., or ask the question with reference=."
        )
    higher = result.question_spec.get("higher_is_better", True)
    coords = list(design.along_coordinates)
    rows, curves = [], {}
    for pair in result.verdict().to_dict("records"):
        a, b = pair["a"], pair["b"]
        if reference not in (a, b):
            continue
        competitor = b if a == reference else a
        sign = (1.0 if a == reference else -1.0) * (1.0 if higher else -1.0)
        data = question.pair_data(a, b)
        centers, lows, highs = [], [], []
        for c in coords:
            part = data[data[along] == c]
            if design.paired:
                d = sign * (part[a].to_numpy(float) - part[b].to_numpy(float))
                low, high = engine.t_interval(d)
                centers.append(float(np.mean(d)))
            else:
                xa = part.loc[part[design.by] == a, design.outcome].to_numpy(float)
                xb = part.loc[part[design.by] == b, design.outcome].to_numpy(float)
                low, high = (sign * v for v in engine.welch_interval(xa, xb))
                low, high = min(low, high), max(low, high)
                centers.append(sign * float(xa.mean() - xb.mean()))
            lows.append(low)
            highs.append(high)
        curves[competitor] = (
            np.asarray(coords, float),
            np.array(centers),
            np.array(lows),
            np.array(highs),
            names(competitor),
        )
        rows.append(
            pd.DataFrame(
                {"competitor": competitor, along: coords, "center": centers, "low": lows, "high": highs}
            )
        )
    colors = level_colors(list(curves), _all_levels(study, question, design.by), palette)
    ax = _draw.get_ax(ax)
    ax.axhline(0, color=_draw.LINE_COLOR, linewidth=1, zorder=0)
    artists = _draw.lines(ax, curves, colors, "band", fill_alpha, line_kws)
    artists["clusters"] = _cluster_bar_rows(
        ax, result, reference, list(curves), colors, cluster_kws, oriented=True
    )
    _draw.finish(
        ax,
        along if xlabel is None else xlabel,
        f"{question.outcome}: {names(reference)} {MINUS} competitor" if ylabel is None else ylabel,
        result.title if title is None else (title or None),
        legend=True,
        handles=artists["lines"],
    )
    data = pd.concat(rows, ignore_index=True)
    data.attrs.update(reference=reference)
    return Plot(ax, "differences", data=data, artists=artists)


def _cluster_bar_rows(ax, result, reference, keys, colors, cluster_kws, oriented=False) -> list:
    """One bar row per pair under the curves, at each significant cluster; rows from top to bottom."""
    table = result.table[result.table["significant"]]
    low, high = ax.get_ylim()
    span = (high - low) or 1.0
    bars, labels = [], []
    pairs = list(zip(result.verdict()["a"], result.verdict()["b"], strict=True))
    for k, (a, b) in enumerate(pairs):
        y = low - (k + 1) * 0.06 * span
        labels.append(  # right of the axes, so it never covers a bar
            ax.text(
                1.01,
                y,
                f"{a} vs {b}",
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=_draw.text_size(7, 2),
                color="#555555",
            )
        )
        for row in table[(table["a"] == a) & (table["b"] == b)].to_dict("records"):
            # Oriented curves: the competitor's colour; group curves: the group that is higher there.
            key = (b if a == reference else a) if oriented else (a if row["mass"] > 0 else b)
            if key in colors:
                bars.append({"y": y, "start": row["start"], "stop": row["stop"], "color": colors[key]})
    if pairs:
        ax.set_ylim(low - (len(pairs) + 1) * 0.06 * span, high)
    return _draw.cluster_bars(ax, bars, cluster_kws) + labels


# ---------------------------------------------------------------------------
# along
# ---------------------------------------------------------------------------


def along(
    study: Study,
    result: ClusterResult,
    *,
    center: str = "mean",
    interval: str | None = "ci",
    confidence: float = 0.95,
    interval_style: str = "band",
    labels: Mapping | None = None,
    palette: Any = None,
    fill_alpha: float | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    legend: Any = True,
    ax: Any = None,
    line_kws: Mapping | None = None,
    interval_kws: Mapping | None = None,
    cluster_kws: Mapping | None = None,
) -> Plot:
    """
    A cluster test as curves: every group's `center` and `interval` at each coordinate (default mean and t
    CI, matching the t-based cluster test), across the units with whole curves, and under the curves one
    bar row per pair marking its significant clusters, coloured as the group that is higher there.

    Returns
    -------
    Plot
        `data`: one row per group and coordinate (`n`, `center`, `low`, `high`); `data.attrs["clusters"]`:
        the significant clusters drawn.
    """
    question = _check(study, result, (ClusterResult,), "along")
    design = question.design
    _data.check_summary(center, interval, confidence)
    by, coordinate, names = design.by, design.along, _namer(labels)
    frame = _frame(question)
    keys = list(question._resolved_once().unit_keys)
    complete = frame.groupby(keys, observed=True)[coordinate].transform("nunique") == len(
        design.along_coordinates
    )
    frame = frame[complete]
    groups = [g for g in design.groups if g in set(frame[by])]
    table = _data.summary_table(frame, [by, coordinate], center, interval, confidence)
    colors = level_colors(groups, _all_levels(study, question, by), palette)
    coords = list(design.along_coordinates)
    xs = np.asarray(coords, dtype=float)
    curves = {}
    for g in groups:
        sub = table[table[by] == g].set_index(coordinate).reindex(coords)
        curves[g] = (
            xs,
            sub["center"].to_numpy(dtype=float),
            sub["low"].to_numpy(dtype=float),
            sub["high"].to_numpy(dtype=float),
            names(g),
        )
    ax = _draw.get_ax(ax)
    artists = _draw.lines(ax, curves, colors, interval_style, fill_alpha, line_kws, interval_kws)
    artists["clusters"] = _cluster_bar_rows(ax, result, None, groups, colors, cluster_kws)
    _draw.finish(
        ax,
        coordinate if xlabel is None else xlabel,
        question.outcome if ylabel is None else ylabel,
        result.title if title is None else (title or None),
        legend=legend,
        handles=artists["lines"],
        legend_title=by,
    )
    table.attrs["clusters"] = result.table[result.table["significant"]].reset_index(drop=True)
    return Plot(ax, "along", data=table, points=frame, artists=artists)


# ---------------------------------------------------------------------------
# estimate (and forest)
# ---------------------------------------------------------------------------


def estimate(
    study: Study,
    results: Any,
    effect_size: str | None = None,
    *,
    reference: Any = None,
    labels: Mapping | None = None,
    palette: Any = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    ax: Any = None,
    center_kws: Mapping | None = None,
    interval_kws: Mapping | None = None,
) -> Plot:
    """
    Estimates with their confidence intervals, nothing recomputed.

    - One per-group `EstimateResult`: a point with its interval per group (a curve along `along`).
    - A pair `EstimateResult`, a test result (its `effect_size`, default the first with an interval), or a
      **list** of them: a forest, one row per result and pair, labelled `"<title>: <reference> vs
      <competitor>"`, oriented on the reference when the question has one (`result.vs()`: positive means
      the reference is better), raw `a - b` otherwise; a line at no effect (0; 0.5 for CLES; 1 on a log
      axis for an odds ratio). Rows must share one estimator.

    Returns
    -------
    Plot
        `data`: the rows drawn (`label`, `title`, `reference`, `competitor`, `center`, `low`, `high`, and
        `significant` for tests).
    """
    many = isinstance(results, (list, tuple))
    items = list(results) if many else [results]
    if not items:
        raise ValueError("estimate() needs at least one result.")
    for r in items:
        if not isinstance(r, (EstimateResult, PairwiseResult)):
            raise TypeError(f"plot.estimate() draws estimate and test results, got {type(r).__name__}.")
    single = items[0]
    if not many and isinstance(single, EstimateResult) and single.method["family"] in ("group", "omnibus"):
        return _group_estimates(
            study, single, labels, palette, xlabel, ylabel, title, ax, center_kws, interval_kws
        )
    if not many and isinstance(single, EstimateResult) and single.question_spec.get("along"):
        return _estimate_curve(study, single, reference, labels, palette, xlabel, ylabel, title, ax)
    rows, estimators, oriented = [], [], False
    for r in items:
        question = _check(study, r, (EstimateResult, PairwiseResult), "estimate")
        if isinstance(r, EstimateResult):
            if r.method["family"] != "pair":
                raise ValueError(f"A forest draws pair estimates; {r.estimator} is a per-group estimate.")
            if r.question_spec.get("along"):
                raise ValueError("A forest row is one number: draw an estimate along a dimension on its own.")
            name, value = r.estimator, "estimate"
            low, high = "ci_low", "ci_high"
        else:
            effects = _effect_names(r)
            with_ci = [e for e in effects if f"{e}_ci_low" in r.table.columns]
            name = effect_size or (with_ci[0] if with_ci else (effects[0] if effects else None))
            if name is None or name not in effects:
                raise ValueError(
                    f"effect_size={effect_size!r} isn't in result {r.title!r} (it reports {effects})."
                )
            value, low, high = name, f"{name}_ci_low", f"{name}_ci_high"
        estimators.append(name)
        ref = reference if reference is not None else r.question_spec.get("reference")
        names = _namer(labels)
        if ref is not None:
            oriented = True
            table = r.vs(ref)
            pairs = list(zip(table["reference"], table["competitor"], strict=True))
            label = [f"{r.title}: {names(a)} vs {names(b)}" for a, b in pairs]
        else:
            table = r.table
            pairs = list(zip(table["a"], table["b"], strict=True))
            label = [f"{r.title}: {names(a)} {MINUS} {names(b)}" for a, b in pairs]
        for i, row in enumerate(table.to_dict("records")):
            rows.append(
                {
                    "label": label[i],
                    "title": r.title,
                    "reference": pairs[i][0],
                    "competitor": pairs[i][1],
                    "center": row[value],
                    "low": row.get(low, np.nan),
                    "high": row.get(high, np.nan),
                    "significant": row.get("significant", None),
                    "color_key": pairs[i][1],
                    "_question": question,
                }
            )
    if len(set(estimators)) > 1:
        raise ValueError(f"A forest draws one estimate; these results report {sorted(set(estimators))}.")
    estimator = estimators[0]
    for y, row in enumerate(rows):
        row["y"] = y
    question = rows[0]["_question"]
    keys = list(dict.fromkeys(r["color_key"] for r in rows))
    by = question.design.by
    colors = level_colors(keys, _all_levels(study, question, by) if by else None, palette)
    own = ax is None
    if own:  # one row per comparison: size the figure to its rows
        import matplotlib.pyplot as plt

        width = max(6.4, 3.6 + 0.075 * max(len(r["label"]) for r in rows))
        _, ax = plt.subplots(figsize=(width, 1.2 + 0.4 * len(rows)))
    artists = _draw.forest(
        ax,
        rows,
        colors,
        _data.NULLS.get(estimator, 0.0),
        estimator in _data.LOG_SCALE,
        center_kws,
        interval_kws,
    )
    default_x = LABELS.get(estimator, estimator) + (" (positive: reference better)" if oriented else "")
    _draw.finish(ax, default_x if xlabel is None else xlabel, ylabel or None, title or None)
    if own:
        ax.figure.tight_layout()
    data = pd.DataFrame(
        [{k: v for k, v in r.items() if not k.startswith("_") and k != "color_key"} for r in rows]
    )
    data.attrs.update(estimator=estimator)
    return Plot(ax, "estimate", data=data, artists=artists)


def _group_estimates(
    study, result, labels, palette, xlabel, ylabel, title, ax, center_kws, interval_kws
) -> Plot:
    question = _check(study, result, (EstimateResult,), "estimate")
    spec, names = result.question_spec, _namer(labels)
    by = spec.get("by") if result.method["family"] == "group" else None
    table = result.table.rename(columns={"estimate": "center", "ci_low": "low", "ci_high": "high"})
    if "low" not in table:
        table["low"] = table["high"] = np.nan
    if spec.get("along"):
        return _estimate_curve(study, result, None, labels, palette, xlabel, ylabel, title, ax)
    keys = list(table[by]) if by else ["all"]
    colors = level_colors(keys, _all_levels(study, question, by) if by else None, palette)
    cells = [
        {
            "pos": i, "width": 0.6, "color_key": k, "values": [],
            "center": r["center"], "low": r["low"], "high": r["high"], "box": None,
        }
        for i, (k, r) in enumerate(zip(keys, table.to_dict("records"), strict=True))
    ]  # fmt: skip
    ax = _draw.get_ax(ax)
    artists, _, _ = _draw.categorical(
        ax, cells, "point", colors, center_kws=center_kws, interval_kws=interval_kws
    )
    _draw.tick_labels(ax, range(len(keys)), [names(k) for k in keys])
    ax.set_xlim(-0.5, len(keys) - 0.5)
    _draw.finish(
        ax,
        (by or "") if xlabel is None else xlabel,
        f"{question.outcome}: {LABELS.get(result.estimator, result.estimator)}" if ylabel is None else ylabel,
        result.title if title is None else (title or None),
    )
    table["position"] = range(len(keys))
    return Plot(ax, "estimate", data=table, artists=artists)


def _estimate_curve(study, result, reference, labels, palette, xlabel, ylabel, title, ax) -> Plot:
    question = _check(study, result, (EstimateResult,), "estimate")
    spec, names = result.question_spec, _namer(labels)
    along_name = spec["along"]
    if result.method["family"] == "pair":
        ref = reference if reference is not None else spec.get("reference")
        table = (
            result.vs(ref)
            if ref is not None
            else result.table.rename(columns={"a": "reference", "b": "competitor"})
        )
        key = "competitor"
    else:
        table, key = result.table, spec.get("by")
    table = table.rename(columns={"estimate": "center", "ci_low": "low", "ci_high": "high"})
    keys = list(dict.fromkeys(table[key])) if key else [None]
    colors = level_colors(
        keys, _all_levels(study, question, question.design.by) if question.design.by else None, palette
    )
    curves = {}
    for k in keys:
        sub = table if key is None else table[table[key] == k]
        sub = sub.sort_values(along_name)
        curves[k] = (
            sub[along_name].to_numpy(float),
            sub["center"].to_numpy(float),
            sub["low"].to_numpy(float) if "low" in sub else np.full(len(sub), np.nan),
            sub["high"].to_numpy(float) if "high" in sub else np.full(len(sub), np.nan),
            names(k),
        )
    ax = _draw.get_ax(ax)
    if result.method["family"] == "pair":
        ax.axhline(_data.NULLS.get(result.estimator, 0.0), color=_draw.LINE_COLOR, linewidth=1, zorder=0)
    artists = _draw.lines(ax, curves, colors)
    _draw.finish(
        ax,
        along_name if xlabel is None else xlabel,
        LABELS.get(result.estimator, result.estimator) if ylabel is None else ylabel,
        result.title if title is None else (title or None),
        legend=len(keys) > 1,
        handles=artists["lines"],
    )
    return Plot(ax, "estimate", data=table, artists=artists)


# ---------------------------------------------------------------------------
# normality, omnibus
# ---------------------------------------------------------------------------


def normality(
    study: Study,
    result: NormalityResult,
    kind: str = "distribution",
    *,
    labels: Mapping | None = None,
    palette: Any = None,
    fill_alpha: float | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    ax: Any = None,
    line_kws: Mapping | None = None,
    fill_kws: Mapping | None = None,
    hist_kws: Mapping | None = None,
    points_kws: Mapping | None = None,
) -> Plot:
    """
    A normality test as the values it tested, per group (or per pair of differences for a paired
    comparison): a density (`kind="distribution"`), a histogram (`"histogram"`) or a normal Q-Q plot
    (`"qq"`: standardized values against normal quantiles; normal values lie on the diagonal). Each legend
    entry gives the test's p; a group the test finds non-normal (`significant`) is written in red.

    Returns
    -------
    Plot
        `data`: the result's rows with the `label` drawn.
    """
    question = _check(study, result, (NormalityResult,), "normality")
    if kind not in ("distribution", "histogram", "qq"):
        raise ValueError(f"kind={kind!r} isn't supported. Choose 'distribution', 'histogram' or 'qq'.")
    design, names = question.design, _namer(labels)
    table = result.table.copy()
    groups, keys, sig = {}, [], {}
    for row in table.to_dict("records"):
        if "a" in row:
            pair = question.pair_data(row["a"], row["b"])
            key = f"{names(row['a'])} {MINUS} {names(row['b'])}"
            values = pair[row["a"]].to_numpy(float) - pair[row["b"]].to_numpy(float)
        elif design.by is not None and design.by in row:
            key = row[design.by]
            values = question.data.loc[question.data[design.by] == key, design.outcome].to_numpy(float)
        else:
            key = "all"
            values = question.data[design.outcome].to_numpy(float)
        p = format_p(row.get("p_corrected", row["p"]))
        label = f"{names(key)} (p {p})" if p.startswith(("<", ">")) else f"{names(key)} (p = {p})"
        groups[key] = (values, label)
        keys.append(key)
        sig[label] = bool(row["significant"])
    table["label"] = [groups[k][1] for k in keys]
    colors = level_colors(
        keys, _all_levels(study, question, design.by) if design.by and "a" not in table else None, palette
    )
    ax = _draw.get_ax(ax)
    if kind == "distribution":
        artists = _draw.kde(ax, groups, colors, fill_alpha, line_kws, fill_kws)
        handles, xl, yl = artists["lines"], design.outcome, "density"
    elif kind == "histogram":
        hists, _ = _draw.histogram(ax, groups, colors, fill_alpha, hist_kws)
        artists = {"bars": hists}
        handles, xl, yl = [h[2][0] for h in hists if len(h[2])], design.outcome, "count"
    else:
        artists = _draw.qq(ax, groups, colors, points_kws)
        handles, xl, yl = artists["points"], "normal quantile", "standardized value"
    if "a" in table:
        xl = f"{design.outcome} (differences)" if kind != "qq" else xl
    _draw.finish(
        ax,
        xl if xlabel is None else xlabel,
        yl if ylabel is None else ylabel,
        result.title if title is None else (title or None),
        legend=True,
        handles=handles,
    )
    legend = ax.get_legend()
    if legend is not None:
        for text in legend.get_texts():
            if sig.get(text.get_text()):
                text.set_color("tab:red")
    return Plot(ax, "normality", data=table, artists=artists)


def omnibus(
    study: Study,
    result: OmnibusResult,
    kind: str = "box",
    *,
    center: str | None = "auto",
    interval: str | None = "auto",
    confidence: float = 0.95,
    points: bool = True,
    connect: bool | None = None,
    order: Sequence | None = None,
    labels: Mapping | None = None,
    palette: Any = None,
    fill_alpha: float | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    seed: int = 0,
    ax: Any = None,
    rotate_ticks: Any = "auto",
    line_kws: Mapping | None = None,
    text_kws: Mapping | None = None,
) -> Plot:
    """
    An omnibus test as all its groups (a box by default; with another `kind`, the center that goes with the
    test and its CI), paired units joined, and the verdict in a corner: test, statistic with its df, p and
    effect size. No brackets: an omnibus test compares no pair.
    """
    question = _check(study, result, (OmnibusResult,), "omnibus")
    design, method, names = question.design, result.method, _namer(labels)
    if center == "auto":
        center = None if kind == "box" else _TEST_CENTER.get(method["test"], "median")
    if interval == "auto":
        interval = None if center is None else "ci"
    connect = bool(design.paired) and points if connect is None else connect
    frame = _frame(question)
    by = design.by
    groups = _data.levels(frame[by], order, list(design.groups))
    colors = level_colors(groups, _all_levels(study, question, by), palette)
    ax = _draw.get_ax(ax)
    artists, rows, table, positions, _, _ = draw_categorical(
        ax, kind, frame, by, None, groups, [None], colors, center, interval, confidence, points, fill_alpha,
        seed, names, {}, jitter=0.0 if connect else 0.25,
    )  # fmt: skip
    if connect:
        keys = list(question._resolved_once().unit_keys)
        wide = frame.pivot_table(index=keys, columns=by, values="value", aggfunc="first", observed=True)
        wide = wide[[g for g in groups if g in wide.columns]]
        xs = np.array([positions[(g, None)] for g in wide.columns])
        lines = [(xs[np.isfinite(r)], r[np.isfinite(r)]) for r in wide.to_numpy(dtype=float)]
        artists["units"] = _draw.connect_units(ax, [ln for ln in lines if ln[0].size > 1], line_kws)
    row = result.table.iloc[0]
    df = f"{row['df1']:.0f}, {row['df2']:.0f}" if "df1" in row else f"{row['df']:.0f}"
    p = format_p(row["p_corrected"])
    stat = f"{_STATISTICS.get(method['test'], 'stat')}({df}) = {row['statistic']:.2f}"
    effect = next(iter(method.get("effect_sizes", {})), None)
    verdict = (
        f"{_TEST_NAMES.get(method['test'], method['test'])}: {stat}, p {p if p[0] in '<>' else '= ' + p}"
    )
    if effect is not None:
        verdict += f", {LABELS.get(effect, effect)} = {row[effect]:.2f}"
    artists["text"] = _draw.corner_text(ax, verdict, text_kws)
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + 0.12 * (high - low))
    _draw.finish(
        ax,
        by if xlabel is None else xlabel,
        question.outcome if ylabel is None else ylabel,
        result.title if title is None else (title or None),
    )
    _draw.rotate_ticks(ax, rotate_ticks)
    data = pd.DataFrame(rows)
    data.attrs.update(table.attrs, verdict=verdict)
    return Plot(ax, "omnibus", data=data, points=frame, artists=artists)


# ---------------------------------------------------------------------------
# result.plot()
# ---------------------------------------------------------------------------

_VIEWS = {
    PairwiseResult: comparison,
    OmnibusResult: omnibus,
    ClusterResult: along,
    NormalityResult: normality,
    EstimateResult: estimate,
}


def plot_result(result: Result, **kwargs: Any) -> Plot:
    """`result.plot()`: the usual view for the result's type, drawn on the study of its question."""
    if isinstance(result, DescribeResult):
        raise ValueError(
            "A description has no figure of its own: draw its data with study.plot.box(...) or "
            "study.plot.histogram(...)."
        )
    for cls, view in _VIEWS.items():
        if isinstance(result, cls):
            return view(result.question.study, result, **kwargs)
    raise TypeError(f"No figure for a {type(result).__name__}.")
