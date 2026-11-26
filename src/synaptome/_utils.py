"""
Small helpers shared across the package: telling scalars from array-likes,
making values JSON-safe, and freezing filter arguments into hashable,
JSON-round-trippable keys (used for stats caching and persistence).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

_ARRAYLIKE_TYPES = (list, tuple, np.ndarray, pd.Series, pd.Index)


def is_arraylike(val: Any) -> bool:
    """Whether `val` should be treated as a sequence of values rather than a scalar tag."""
    return isinstance(val, _ARRAYLIKE_TYPES)


def json_safe(val: Any) -> Any:
    """
    Converts numpy/pandas scalars into plain Python types that `json.dump`
    accepts (`np.float64` -> `float`, `np.bool_` -> `bool`, `pd.Timestamp`
    -> ISO string, ...). Anything else is returned unchanged.

    Usable directly as `json.dump(..., default=json_safe)` too: in that
    role it is only called on objects `json` can't serialize itself, and
    raises `TypeError` for anything it can't convert either.
    """
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, pd.Timestamp):
        return val.isoformat()
    return val


def json_default(val: Any) -> Any:
    """`json.dump(..., default=json_default)` hook: converts what it can, raises otherwise."""
    converted = json_safe(val)
    if converted is val:
        raise TypeError(f"Object of type {type(val).__name__} is not JSON serializable.")
    return converted


def freeze_filter(val: Any) -> tuple | None:
    """
    Normalizes a scalar-or-sequence-or-None argument into a hashable tuple:
    `None` stays `None`, a scalar becomes a 1-tuple, a sequence becomes a
    tuple of JSON-safe scalars (order preserved).
    """
    if val is None:
        return None
    if is_arraylike(val):
        return tuple(json_safe(v) for v in val)
    return (json_safe(val),)


def sorted_filter(val: Any) -> tuple | None:
    """Same as `freeze_filter`, but sorted first -- for value sets where order doesn't matter."""
    if not is_arraylike(val):
        return freeze_filter(val)
    return freeze_filter(sorted(val, key=_sort_key))


def freeze_filters(filters: Mapping[str, Any] | None) -> tuple | None:
    """
    Normalizes a `{column: value(s)}` filter dict into a hashable,
    key-order-independent tuple `((column, (v1, v2, ...)), ...)`, sorted by
    column. `None` or empty gives `None`.
    """
    if not filters:
        return None
    return tuple(sorted((k, sorted_filter(v)) for k, v in filters.items()))


def filters_to_json(frozen: tuple | None) -> list | None:
    """`freeze_filters` output -> JSON-safe nested lists."""
    if not frozen:
        return None
    return [[k, list(v) if v is not None else None] for k, v in frozen]


def filters_from_json(data: list | None) -> tuple | None:
    """Inverse of `filters_to_json`."""
    if not data:
        return None
    return tuple((k, tuple(v) if v is not None else None) for k, v in data)


def filters_to_dict(frozen: tuple | None) -> dict:
    """`freeze_filters` output -> a plain `{column: [values]}` dict, usable as `filters=` again."""
    if not frozen:
        return {}
    return {k: list(v) if v is not None else None for k, v in frozen}


def match_values(series: pd.Series, vals: Any) -> np.ndarray:
    """
    Boolean mask of the entries of `series` matching `vals`: a single value, a list of values, or a
    `slice(low, high)` (inclusive; either end may be None; no step).
    """
    if isinstance(vals, slice):
        if vals.step is not None:
            raise ValueError("Coordinate slices can't have a step.")
        hit = np.ones(len(series), dtype=bool)
        if vals.start is not None:
            hit &= (series >= vals.start).to_numpy()
        if vals.stop is not None:
            hit &= (series <= vals.stop).to_numpy()
        return hit
    wanted = list(vals) if is_arraylike(vals) else [vals]
    return series.isin(wanted).to_numpy()


def _sort_key(v: Any) -> tuple:
    """Total order over mixed scalars (numbers before strings, NaN/None last) so sorting never raises."""
    v = json_safe(v)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return (2, "")
    if isinstance(v, (bool, int, float)):
        return (0, v)
    return (1, str(v))
