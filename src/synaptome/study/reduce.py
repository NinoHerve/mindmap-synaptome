"""
Named reductions of dimensions and unit levels: mean, median, sum, count, slope, auc, first, last, at.

A reduction spec maps a dimension or a unit level to a reducer: `{"time": "slope", "run": "mean"}`. `at`
takes the coordinate to keep: `{"time": ("at", 12)}`. Used by `Study.to_df` / `Study.table` and, later, by
questions.

Every reducer skips missing values. On booleans, `mean` gives the proportion of True values and `sum`
their number. Ordered reducers (`slope`, `auc`, `first`, `last`, `at`) need
coordinates, so they apply to dimensions only; unit levels take `mean`, `median`, `sum` or `count`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["LEVEL_REDUCERS", "REDUCERS", "parse_reduce", "reduce_dim", "reduce_level"]

REDUCERS = ("mean", "median", "sum", "count", "slope", "auc", "first", "last", "at")
LEVEL_REDUCERS = ("mean", "median", "sum", "count")
# Reducers that need numbers; the others also work on categories, strings and booleans.
_NUMERIC = frozenset({"mean", "median", "sum", "slope", "auc"})
_NO_COORD = object()


def parse_reduce(spec: Mapping[str, Any] | None) -> dict[str, tuple[str, Any]]:
    """
    Checks a reduction spec and normalizes it to `{name: (reducer, coordinate)}`.

    Parameters
    ----------
    spec: dict, optional
        `{dimension or level: reducer}`, where a reducer is one of `REDUCERS` given by name, or
        `("at", coordinate)`.

    Returns
    -------
    dict[str, tuple[str, Any]]
        The coordinate is only meaningful for `at`.
    """
    out: dict[str, tuple[str, Any]] = {}
    for name, how in (spec or {}).items():
        if isinstance(how, (tuple, list)):
            if len(how) != 2 or how[0] != "at":
                raise ValueError(f"Reducer for {name!r} must be a name or ('at', coordinate), got {how!r}.")
            out[name] = ("at", how[1])
        elif how == "at":
            raise ValueError(f"Reducer 'at' needs a coordinate: write {{{name!r}: ('at', <coordinate>)}}.")
        elif how in REDUCERS:
            out[name] = (how, _NO_COORD)
        else:
            raise ValueError(f"Unknown reducer {how!r} for {name!r}. Choose from {list(REDUCERS)}.")
    return out


def _check_values(values: pd.Series, how: str, what: str) -> None:
    if how in ("mean", "sum") and pd.api.types.is_bool_dtype(values):
        return  # the proportion / the number of True values
    if how in _NUMERIC and not _is_numeric(values):
        raise TypeError(
            f"Can't reduce {what} with {how!r}: values aren't numeric. Use 'count', 'first', 'last' or 'at'."
        )


def _is_numeric(values: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)


def reduce_dim(
    frame: pd.DataFrame,
    value: str,
    dim: str,
    how: tuple[str, Any],
    keys: Sequence[str],
    scale: str | None = None,
) -> pd.DataFrame:
    """
    Collapses dimension `dim` of a long table: one row per combination of the other `keys`.

    Parameters
    ----------
    frame: pd.DataFrame
        Long table with the `keys` columns, the `dim` column and the `value` column.

    value: str
        Column holding the values.

    dim: str
        Dimension to reduce; ordered reducers use its coordinates (ragged across units is fine).

    how: tuple[str, Any]
        `(reducer, coordinate)` as returned by `parse_reduce`.

    keys: sequence of str
        Columns that identify a row once `dim` is gone (unit ids and the remaining dimensions).

    scale: str, optional
        Scale of the dimension's coordinates (`Dim.effective_scale`). `slope` and `auc` need `"interval"`
        or `"ratio"`; `first` and `last` need an ordered scale. None skips these checks.

    Returns
    -------
    pd.DataFrame
        Columns `keys` and `value`.
    """
    name, coord = how
    _check_values(frame[value], name, f"dimension {dim!r}")
    if name in ("slope", "auc") and not _is_numeric(frame[dim]):
        raise TypeError(f"Can't take the {name} along {dim!r}: its coordinates aren't numeric.")
    if name in ("slope", "auc") and scale in ("nominal", "ordinal"):
        raise ValueError(
            f"Can't take the {name} along {dim!r}: its scale is {scale}, so the distances between its "
            f"coordinates mean nothing. The {name} needs an interval or ratio dimension."
        )
    if name in ("first", "last") and scale == "nominal":
        raise ValueError(
            f"Can't take the {name} value along {dim!r}: it is nominal (its coordinates have no order). "
            f"Use ('at', coordinate) to pick one coordinate."
        )
    keys = list(keys)
    if name == "at":
        hit = frame[frame[dim] == coord]
        if hit.empty and len(frame):
            shown = sorted(frame[dim].unique().tolist(), key=str)[:10]
            raise ValueError(f"No coordinate {coord!r} along {dim!r} (coordinates include {shown}).")
        out = frame[keys].drop_duplicates().merge(hit[[*keys, value]], on=keys, how="left")
        return out.reset_index(drop=True)
    if name in ("mean", "median", "sum", "count"):
        return _aggregate(frame, value, name, keys)

    present = frame.dropna(subset=[value]).sort_values(dim, kind="stable")
    if present.empty:
        picked = pd.DataFrame({**{k: frame[k].iloc[:0] for k in keys}, value: pd.Series(dtype=float)})
    elif name in ("first", "last"):
        picked = present.groupby(keys, sort=False, dropna=False)[value].agg(name).reset_index()
    else:
        fn = _slope if name == "slope" else _trapezoid
        picked = (
            present.groupby(keys, sort=False, dropna=False)[[dim, value]]
            .apply(lambda g: fn(g[dim].to_numpy(dtype=float), g[value].to_numpy(dtype=float)))
            .rename(value)
            .reset_index()
        )
    out = frame[keys].drop_duplicates().merge(picked, on=keys, how="left")
    if name in ("slope", "auc"):
        out[value] = out[value].astype("float64")
    return out.reset_index(drop=True)


def reduce_level(frame: pd.DataFrame, value: str, level: str, how: tuple[str, Any], keys: Sequence[str]):
    """
    Collapses the units of `level` into their parent: one row per combination of the other `keys`.

    Parameters
    ----------
    frame: pd.DataFrame
        Long table with the `keys` columns and the `value` column (the `level` column is dropped).

    value: str
        Column holding the values.

    level: str
        The unit level to reduce.

    how: tuple[str, Any]
        `(reducer, coordinate)`; unit levels take only `LEVEL_REDUCERS`, since unit ids have no order.

    keys: sequence of str
        Columns that identify a row once `level` is gone (parent unit ids and the dimensions).

    Returns
    -------
    pd.DataFrame
        Columns `keys` and `value`.
    """
    name = how[0]
    if name not in LEVEL_REDUCERS:
        raise ValueError(
            f"Level {level!r} can't be reduced with {name!r}: units have no order. "
            f"Choose from {list(LEVEL_REDUCERS)}."
        )
    _check_values(frame[value], name, f"level {level!r}")
    return _aggregate(frame, value, name, list(keys))


def _aggregate(frame: pd.DataFrame, value: str, name: str, keys: list[str]) -> pd.DataFrame:
    grouped = frame.groupby(keys, sort=False, dropna=False)[value]
    if name == "count":
        return grouped.count().astype("int64").reset_index()
    values = frame[value].astype("float64")
    grouped = values.groupby([frame[k] for k in keys], sort=False, dropna=False)
    # pandas sums an all-missing group to 0; a sum of nothing observed is missing, not zero.
    out = grouped.sum(min_count=1) if name == "sum" else grouped.agg(name)
    return out.rename(value).reset_index()


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of y on x; NaN with fewer than two distinct x."""
    if len(x) < 2 or np.ptp(x) == 0:
        return np.nan
    dx = x - x.mean()
    return float(np.sum(dx * (y - y.mean())) / np.sum(dx * dx))


def _trapezoid(x: np.ndarray, y: np.ndarray) -> float:
    """Area under y(x) by the trapezoidal rule (x sorted); NaN with fewer than two points."""
    if len(x) < 2:
        return np.nan
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2))
