"""
The numbers a view draws: the frame of values (after `subset`, `reduce` and the `unit` collapse, with a
record of what was pooled), centers and intervals, box statistics, ECDFs and Bland-Altman agreement. No
drawing here; `_draw.py` renders these numbers and nothing else, so a figure can't show another summary
than the one in `Plot.data`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from matplotlib.cbook import boxplot_stats

from .._utils import match_values
from ..estimates import get as get_estimator

if TYPE_CHECKING:
    from ..study import Study

__all__ = [
    "ANNOTATIONS",
    "CENTERS",
    "INTERVALS",
    "LOG_SCALE",
    "NULLS",
    "View",
    "agreement",
    "annotation_lines",
    "box_summary",
    "check_annotate",
    "check_summary",
    "ecdf",
    "ecdf_median",
    "effect_label",
    "levels",
    "moving_average",
    "oriented_differences",
    "pair_frame",
    "stars",
    "summarize",
    "summary_table",
    "view_frame",
]

CENTERS = ("mean", "median", "proportion")
INTERVALS = ("iqr", "sd", "sem", "ci")
UNIT_REDUCERS = ("mean", "median")


# ---------------------------------------------------------------------------
# The frame of a view.
# ---------------------------------------------------------------------------


@dataclass
class View:
    """
    The values a view draws, with what it pooled.

    Attributes
    ----------
    frame: pd.DataFrame
        One row per value drawn: the id columns, the columns used (`x`, `hue`, ...) and `value`.
    variable: str
    level: str
        The level of the values (after `reduce`, or `unit`).
    all_levels: dict
        `{column: every level in the study}` for the grouping columns, in a stable order (colours).
    pooled: dict
        `n_values`, `n_units`, `level`, `dims` (dimensions pooled over) and `unit` (collapsed to).
    """

    frame: pd.DataFrame
    variable: str
    level: str
    all_levels: dict = field(default_factory=dict)
    pooled: dict = field(default_factory=dict)

    @property
    def is_pooled(self) -> bool:
        """Several values per unit in some cell: the figure pools them."""
        return bool(self.pooled.get("dims")) or self.pooled.get("several_per_unit", False)

    def describe(self) -> str:
        """`"7,000 values from 16 subjects, pooled over source"`."""
        p = self.pooled
        text = f"{p['n_values']:,} values from {p['n_units']:,} {_plural(p['level'], p['n_units'])}"
        if p.get("dims"):
            text += f", pooled over {', '.join(p['dims'])}"
        return text


def _plural(word: str, n: int) -> str:
    return word if n == 1 else word + ("es" if word.endswith(("s", "x", "ch", "sh")) else "s")


def _frame_level(study: Study, frame: pd.DataFrame) -> str:
    best, size = None, -1
    for lvl in study.units.levels:
        keys = study.units.key_columns(lvl.name)
        if lvl.name in frame.columns and all(k in frame.columns for k in keys) and len(keys) > size:
            best, size = lvl.name, len(keys)
    return best


def _stable_levels(study: Study, name: str, column: pd.Series) -> list:
    """Every level of a grouping column in a stable order: declared categories, else sorted values."""
    if name in study.variables and study.variables[name].categories:
        return list(study.variables[name].categories)
    values = list(pd.unique(column.dropna()))
    try:
        return sorted(values)
    except TypeError:
        return sorted(values, key=str)


def view_frame(
    study: Study,
    variable: str,
    columns: Sequence[str | None] = (),
    subset: Mapping[str, Any] | None = None,
    reduce: Mapping[str, Any] | None = None,
    unit: str | None = None,
    unit_reduce: str = "mean",
) -> View:
    """
    The values of `variable` a view draws.

    `columns` (`x`, `hue`, ...) and the keys of `subset` may be dimensions of the variable, unit levels, or
    variables at its level or above (joined, as `to_df(with_=...)`). Dimensions and levels not used are
    **pooled**; `unit=<level>` first collapses the values to one per unit (and per cell of `columns`) with
    `unit_reduce`.
    """
    var = study.variables[variable]
    columns = [c for c in dict.fromkeys(columns) if c is not None]
    subset = dict(subset or {})
    if unit_reduce not in UNIT_REDUCERS:
        raise ValueError(f"Unknown unit_reduce {unit_reduce!r}. Choose from {list(UNIT_REDUCERS)}.")
    names = set(var.dim_names) | {lvl.name for lvl in study.units.levels}
    joins = [c for c in dict.fromkeys([*columns, *subset]) if c not in names and c != variable]
    unknown = [c for c in joins if c not in study.variables]
    if unknown:
        raise ValueError(
            f"{unknown[0]!r} isn't a dimension of {variable!r} ({list(var.dim_names)}), a unit level, or a "
            f"variable of the study."
        )
    frame = study.to_df(variable, with_=joins or None, reduce=reduce)
    missing = [c for c in [*columns, *subset] if c not in frame.columns]
    if missing:
        raise ValueError(
            f"{missing[0]!r} isn't left in the values of {variable!r} after `reduce` (columns: "
            f"{[c for c in frame.columns if c != variable]})."
        )
    all_levels = {c: _stable_levels(study, c, frame[c]) for c in columns}
    for key, vals in subset.items():
        if isinstance(vals, Mapping) and set(vals) == {"between"}:
            vals = slice(*vals["between"])
        frame = frame[match_values(frame[key], vals)]
    if frame.empty or frame[variable].isna().all():
        raise ValueError(f"No values of {variable!r} are left after `subset` {subset}.")
    level = _frame_level(study, frame)
    frame = frame.rename(columns={variable: "value"})
    if pd.api.types.is_bool_dtype(frame["value"]):
        frame["value"] = frame["value"].astype(float)

    dims_left = [
        d for d in var.dim_names if d in frame.columns and d not in columns and frame[d].nunique() > 1
    ]
    unit_keys = study.units.key_columns(level)
    if unit is not None:
        if unit not in study.units:
            raise ValueError(
                f"unit={unit!r} isn't a level of the study ({[lv.name for lv in study.units.levels]})."
            )
        keys = study.units.key_columns(unit)
        if not all(k in frame.columns for k in keys):
            raise ValueError(
                f"unit={unit!r} isn't at or above the level of {variable!r} ({level!r}): its values can't be "
                "collapsed to it."
            )
        by = [*columns, *[k for k in keys if k not in columns]]
        frame = frame.groupby(by, as_index=False, observed=True, sort=False)["value"].agg(unit_reduce)
        level, unit_keys, dims_left = unit, keys, []
    n_units = len(frame[unit_keys].drop_duplicates())
    cells = frame.groupby([*columns, *unit_keys], observed=True, sort=False).size() if len(frame) else []
    pooled = {
        "n_values": int(frame["value"].notna().sum()),
        "n_units": int(n_units),
        "level": level,
        "dims": dims_left,
        "unit": unit,
        "several_per_unit": bool(len(cells) and (np.asarray(cells) > 1).any()),
    }
    return View(frame.reset_index(drop=True), variable, level, all_levels, pooled)


def pair_frame(view: View, study: Study, by: str, a: Any, b: Any, keep: Sequence[str] = ()) -> pd.DataFrame:
    """
    Values at `by=a` and `by=b` side by side (columns `a` and `b`), matched by unit and by every remaining
    coordinate, complete pairs only.
    """
    frame = view.frame
    present = list(pd.unique(frame[by]))
    for level in (a, b):
        if level not in present:
            raise ValueError(f"{level!r} isn't a level of {by!r} here ({present}).")
    index = [c for c in frame.columns if c not in ("value", by)]
    wide = frame[frame[by].isin([a, b])].pivot_table(
        index=index, columns=by, values="value", aggfunc="first", observed=True
    )
    if a not in wide.columns or b not in wide.columns:
        return pd.DataFrame(columns=[*index, a, b])
    wide = wide[[a, b]].dropna().reset_index()
    wide.columns.name = None
    return wide


# ---------------------------------------------------------------------------
# Centers and intervals.
# ---------------------------------------------------------------------------


def check_summary(center: str | None, interval: str | None, confidence: float = 0.95) -> None:
    """Validates a `center` / `interval` / `confidence` choice, naming the allowed values."""
    if center is not None and center not in CENTERS:
        raise ValueError(f"center={center!r} isn't supported. Choose from {list(CENTERS)} or None.")
    if interval is not None and interval not in INTERVALS:
        raise ValueError(f"interval={interval!r} isn't supported. Choose from {list(INTERVALS)} or None.")
    if interval in ("sd", "sem", "ci") and center is None:
        raise ValueError(
            f"interval={interval!r} is drawn around a center: also pass center='mean' or 'median'."
        )
    if interval in ("sd", "sem") and center != "mean":
        raise ValueError(f"interval={interval!r} goes with center='mean'; for a median use 'iqr' or 'ci'.")
    if interval == "ci" and not (isinstance(confidence, (int, float)) and 0 < confidence < 1):
        raise ValueError(f"`confidence` must be a number between 0 and 1, got {confidence!r}.")


def summarize(values: Any, center: str | None, interval: str | None, confidence: float = 0.95) -> dict:
    """
    One group's `n`, `center`, `low` and `high`, as drawn.

    `center`: `"mean"`, `"median"` or `"proportion"` (the share of 1s of a 0/1 outcome). `interval`:
    `"iqr"` (25th-75th percentiles), `"sd"` / `"sem"` (mean +/- one SD / SE), or `"ci"`, the `confidence`
    interval of the center from the estimator registry (t for the mean, exact binomial for the median,
    Wilson for a proportion), the same one `q.estimate` reports. NaN where the sample is too small.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    out = {"n": int(v.size), "center": np.nan, "low": np.nan, "high": np.nan}
    if v.size == 0:
        return out
    if center == "proportion" and not np.isin(v, (0.0, 1.0)).all():
        raise ValueError("center='proportion' needs 0/1 (True/False) values.")
    if center is not None:
        out["center"] = float(np.median(v) if center == "median" else np.mean(v))
    if interval == "iqr":
        out["low"], out["high"] = (float(q) for q in np.percentile(v, [25, 75]))
    elif interval in ("sd", "sem") and v.size > 1:
        spread = np.std(v, ddof=1) / (np.sqrt(v.size) if interval == "sem" else 1.0)
        out["low"], out["high"] = out["center"] - spread, out["center"] + spread
    elif interval == "ci":
        low, high = get_estimator(center).intervals["any"](v, level=confidence)
        out["low"], out["high"] = float(low), float(high)
    return out


def box_summary(values: Any) -> dict:
    """Matplotlib's box statistics (median, quartiles, 1.5 IQR whiskers, fliers): what `ax.bxp` draws."""
    v = np.asarray(values, dtype=float)
    return boxplot_stats(v[np.isfinite(v)])[0]


def summary_table(
    frame: pd.DataFrame,
    by: Sequence[str],
    center: str | None,
    interval: str | None,
    confidence: float = 0.95,
    box: bool = False,
) -> pd.DataFrame:
    """One row per combination of `by`: `n`, `center`, `low`, `high` (+ box statistics when `box`)."""
    rows = []
    groups = frame.groupby(list(by), sort=False, observed=True) if by else [((), frame)]
    for key, group in groups:
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key, strict=True))
        row.update(summarize(group["value"], center, interval, confidence))
        if box:
            stats = box_summary(group["value"])
            row.update({k: float(stats[k]) for k in ("q1", "q3", "whislo", "whishi")})
            row["median"] = float(stats["med"])
        rows.append(row)
    table = pd.DataFrame(rows)
    table.attrs.update(center=center, interval=interval, confidence=confidence if interval == "ci" else None)
    return table


def levels(series: pd.Series, order: Sequence | None = None, all_levels: Sequence | None = None) -> list:
    """The levels to draw: `order` (checked) if given, else those present in their stable order."""
    present = list(pd.unique(series.dropna()))
    if order is not None:
        order = list(order)
        missing = [v for v in order if v not in present]
        if missing:
            raise ValueError(f"`order` entries {missing} aren't in the data (available: {present}).")
        return order
    if all_levels is not None:
        return [v for v in all_levels if v in present] + [v for v in present if v not in all_levels]
    return present


def moving_average(xs: Any, values: Any, width: float) -> np.ndarray:
    """
    Centered moving average of `values` at `xs`, over a window `width` wide in x units (shrinking at the
    edges, no padding). NaN where the window holds no finite value. For display only.
    """
    xs, values = np.asarray(xs, dtype=float), np.asarray(values, dtype=float)
    order = np.argsort(xs, kind="stable")
    sx, sv = xs[order], values[order]
    ok = np.isfinite(sv)
    sums = np.concatenate([[0.0], np.cumsum(np.where(ok, sv, 0.0))])
    counts = np.concatenate([[0], np.cumsum(ok)])
    lo = np.searchsorted(sx, sx - width / 2, side="left")
    hi = np.searchsorted(sx, sx + width / 2, side="right")
    n = counts[hi] - counts[lo]
    smoothed = np.full(sx.shape, np.nan)
    np.divide(sums[hi] - sums[lo], n, out=smoothed, where=n > 0)
    out = np.empty_like(smoothed)
    out[order] = smoothed
    return out


# ---------------------------------------------------------------------------
# ECDF and agreement.
# ---------------------------------------------------------------------------


def ecdf(values: Any) -> tuple[np.ndarray, np.ndarray]:
    """The empirical CDF: the sorted finite values and the share of values at or below each, `(i + 1) / n`."""
    v = np.sort(np.asarray(values, dtype=float))
    v = v[np.isfinite(v)]
    return v, np.arange(1, v.size + 1) / v.size if v.size else np.array([])


def ecdf_median(samples: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    """
    The median of several ECDFs (one per unit), on the grid of their pooled distinct values: at each value,
    the median over units of the share of that unit's values at or below it.
    """
    clean = [np.sort(np.asarray(s, dtype=float)[np.isfinite(np.asarray(s, dtype=float))]) for s in samples]
    clean = [s for s in clean if s.size]
    if not clean:
        return np.array([]), np.array([])
    grid = np.unique(np.concatenate(clean))
    curves = np.vstack([np.searchsorted(s, grid, side="right") / s.size for s in clean])
    return grid, np.median(curves, axis=0)


def agreement(
    pairs: pd.DataFrame, reference: Any, competitor: Any, factor: float = 1.96
) -> tuple[pd.DataFrame, dict]:
    """
    Bland-Altman agreement of `competitor` with `reference` on matched pairs (`pair_frame` output).

    Returns
    -------
    (points, summary)
        `points`: the pair columns plus `mean` (of the two values) and `difference` (competitor -
        reference). `summary`: `competitor`, `n`, `bias` (mean difference), `sd` (ddof 1), `low`, `high`
        (`bias -/+ factor * sd`, the 95% limits of agreement by default).
    """
    points = pairs.copy()
    points["mean"] = (pairs[competitor] + pairs[reference]) / 2
    points["difference"] = pairs[competitor] - pairs[reference]
    d = points["difference"].to_numpy(dtype=float)
    n = int(d.size)
    bias = float(d.mean()) if n else np.nan
    sd = float(d.std(ddof=1)) if n > 1 else np.nan
    summary = {
        "competitor": competitor,
        "reference": reference,
        "n": n,
        "bias": bias,
        "sd": sd,
        "low": bias - factor * sd,
        "high": bias + factor * sd,
    }
    return points, summary


# ---------------------------------------------------------------------------
# Result annotations.
# ---------------------------------------------------------------------------

#: Where an effect means "no difference", and the effects read on a log scale.
NULLS = {"cles": 0.5, "odds_ratio": 1.0}
LOG_SCALE = ("odds_ratio",)
SYMBOLS = {
    "cohens_dz": "dz",
    "hedges_gz": "gz",
    "cohens_d": "d",
    "hedges_g": "g",
    "rank_biserial": "r",
    "cles": "CLES",
    "mean_diff": "Δmean",
    "hodges_lehmann": "HL",
    "prop_diff": "Δp",
    "odds_ratio": "OR",
}
_UNSTANDARDIZED = ("mean_diff", "hodges_lehmann", "prop_diff")
ANNOTATIONS = ("stars", "p", "effect", "n", "n_eff")
PAIRED_ANNOTATIONS = ("counts", "winrate")


def stars(p: Any) -> str:
    """Significance stars at .001 / .01 / .05; `"ns"` otherwise (and for a missing p)."""
    if p is None or pd.isna(p):
        return "ns"
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def effect_label(name: str, value: Any) -> str:
    """`r=+0.42`, `HL=+0.0421`, `OR=6.2`: one effect size as annotated."""
    if value is None or pd.isna(value):
        number = "NA"
    elif name in LOG_SCALE:
        number = f"{value:.2g}"
    elif name in _UNSTANDARDIZED:
        number = f"{value:+.3g}"
    else:
        number = f"{value:+.2f}"
    return f"{SYMBOLS.get(name, name)}={number}"


def check_annotate(annotate: Any, effect_sizes: Sequence[str], paired: bool) -> tuple:
    """`annotate` as a tuple, unknown keys refused with the ones this result offers."""
    if annotate is None:
        return ()
    annotate = (annotate,) if isinstance(annotate, str) else tuple(annotate)
    allowed = (*ANNOTATIONS, *(PAIRED_ANNOTATIONS if paired else ()), *effect_sizes)
    unknown = [k for k in annotate if k not in allowed]
    if unknown:
        hint = " ('counts' / 'winrate' need paired units)" if set(unknown) & set(PAIRED_ANNOTATIONS) else ""
        raise ValueError(f"Unknown annotation key(s) {unknown}{hint}. Choose from {list(allowed)}.")
    return annotate


def annotation_lines(
    annotate: Sequence[str], row: Mapping, effect_size: str | None, diffs: np.ndarray | None = None
) -> list[str]:
    """
    The text for one comparison, in `annotate` order, from one row of a test result (`vs()` orientation),
    and the oriented per-unit differences for `"counts"` (better / tied / worse) and `"winrate"`.
    """
    from ..results.format import format_p

    lines = []
    for key in annotate:
        if key == "stars":
            lines.append(stars(row.get("p_corrected", row.get("p"))))
        elif key == "p":
            p = format_p(row.get("p_corrected", row.get("p")))
            lines.append(f"p {p}" if p.startswith(("<", ">")) else f"p = {p}")
        elif key == "effect" and effect_size is not None:
            lines.append(effect_label(effect_size, row.get(effect_size)))
        elif key == "n":
            n = row.get("n", None)
            lines.append(
                f"n = {int(n)}"
                if n is not None and not pd.isna(n)
                else f"n = {row.get('n_reference')}/{row.get('n_competitor')}"
            )
        elif key == "n_eff" and not pd.isna(row.get("n_eff", np.nan)):
            lines.append(f"n_eff = {row['n_eff']:.0f}")
        elif key == "counts" and diffs is not None:
            lines.append(f"{int((diffs > 0).sum())}/{int((diffs == 0).sum())}/{int((diffs < 0).sum())}")
        elif key == "winrate" and diffs is not None and diffs.size:
            lines.append(f"{(diffs > 0).mean() - 0.5:+.0%}")
        elif key in row and key not in ("p", "n"):
            lines.append(effect_label(key, row[key]))
    return lines


def oriented_differences(
    pair: pd.DataFrame, a: Any, b: Any, reference: Any, higher_is_better: bool
) -> np.ndarray:
    """
    Per-unit differences of a paired pair (`pair_data` with columns `a`, `b`) oriented so that positive means
    `reference` is better.
    """
    d = pair[a].to_numpy(dtype=float) - pair[b].to_numpy(dtype=float)
    if reference == b:
        d = -d
    return d if higher_is_better else -d
