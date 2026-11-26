"""
Resolution of a question's roles into a design and an analysis table (DESIGN.md 5.3):
subset -> reduce -> paired or independent from where `by` lives -> analysis table.

Built only on the study's public pieces (`to_df`, `units`, `variables`, the reducers).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, pairwise
from typing import TYPE_CHECKING, Any

import pandas as pd

from .._utils import _sort_key, match_values
from ..study.reduce import parse_reduce, reduce_dim, reduce_level
from ..study.variables import ORDERED_SCALES
from .design import Design

if TYPE_CHECKING:
    from ..study import Study, Variable

__all__ = ["Resolved", "resolve"]

_CATEGORICAL = ("category", "string", "bool")


@dataclass(frozen=True)
class Resolved:
    """What resolving a question gives: the analysis table, its unit columns, the design, what was read."""

    table: pd.DataFrame
    unit_keys: tuple[str, ...]
    design: Design
    definitions: tuple


def resolve(
    study: Study,
    kind: str,
    outcome: str,
    by: str | None = None,
    along: str | None = None,
    subset: Mapping[str, Any] | None = None,
    reduce: Mapping[str, Any] | None = None,
    unit: str | None = None,
    reference: Any = None,
    pairs: Sequence[tuple] | None = None,
    higher_is_better: bool | None = None,
    keep: Sequence[str] = (),
) -> Resolved:
    """
    Resolves a question on `study`. See `Question` for the meaning of each role. `keep` names extra
    dimensions of the outcome to keep unreduced in the table (used to resolve replicate draws exactly like
    the outcome they replicate).

    Returns
    -------
    Resolved

    Raises
    ------
    ValueError
        When the roles make an invalid design (the guard rails of DESIGN.md 5.4), naming the fix.
    """
    var = study.variables[outcome]
    units = study.units
    level = var.level
    dims = {d.name: d for d in var.dims}
    spec = parse_reduce(reduce)
    definitions: dict[str, Variable] = {outcome: var}
    level_keys = units.key_columns(level)

    frame = study.to_df(outcome)
    frame = _apply_subset(study, frame, outcome, var, subset or {}, definitions)
    if frame.empty:
        raise ValueError(f"No values of {outcome!r} are left after `subset` {dict(subset or {})}.")

    for role, name in (("by", by), ("along", along)):
        if name is not None and name in spec:
            raise ValueError(f"Can't reduce {name!r}: it is the question's `{role}`, which must be kept.")

    # -- the unit of independence ------------------------------------------------------------------
    unit_is_dim = unit is not None and unit in dims
    if unit_is_dim:
        if unit in spec:
            raise ValueError(f"Can't reduce {unit!r}: it is the question's `unit`.")
        scale = dims[unit].effective_scale(frame[unit])
        if scale not in ORDERED_SCALES:
            raise ValueError(
                f"unit={unit!r} pairs observations on the coordinates of {unit!r}, which is {scale} (no "
                f"order). Only an ordered dimension (ordinal, interval or ratio) can be the unit."
            )
        levels_named = [n for n in spec if n in units]
        if levels_named:
            raise ValueError(
                f"`reduce` names level(s) {levels_named}, but unit={unit!r} pairs within one {level}: "
                f"reduce dimensions only."
            )
        n_level_units = len(frame[level_keys].drop_duplicates())
        if n_level_units != 1:
            raise ValueError(
                f"unit={unit!r} pairs observations along {unit!r} within one {level}, but {n_level_units} "
                f"{level} units are left. Keep one with subset={{{level!r}: <id>}}."
            )
        path: tuple[str, ...] = (level,)
        unit_level = level
    else:
        unit_level = _default_unit(units, level, spec) if unit is None else unit
        units.level(unit_level)
        path = _upward_path(units, level, unit_level, outcome)
        unreduced = [lv for lv in path[:-1] if lv not in spec]
        if unreduced:
            lv = unreduced[0]
            raise ValueError(
                f"{outcome!r} is measured per {lv}, below the unit {unit_level!r}: reduce the {lv}s to "
                "one value "
                f"per {unit_level} first, e.g. reduce={{{lv!r}: 'mean'}}. Otherwise each {lv} would count as "
                f"an independent observation (pseudo-replication)."
            )
        stray = [n for n in spec if n in units and n not in path[:-1]]
        if stray:
            raise ValueError(
                f"`reduce` names level(s) {stray}, which aren't between {outcome!r}'s level {level!r} "
                "and the "
                f"unit {unit_level!r}."
            )
    unknown = [n for n in spec if n not in dims and n not in units]
    if unknown:
        raise ValueError(f"`reduce` names {unknown}, which are neither dimensions of {outcome!r} nor levels.")

    # -- the factor ----------------------------------------------------------------------------------
    role, by_level = None, None
    if by is not None:
        role, by_level = _classify_by(
            study, outcome, var, by, unit, unit_is_dim, unit_level, path, definitions
        )

    if along is not None:
        if along not in dims:
            raise ValueError(f"along={along!r} isn't a dimension of {outcome!r} (dimensions: {list(dims)}).")
        if along in (by, unit):
            raise ValueError(f"along={along!r} can't also be the question's `by` or `unit`.")
        scale = dims[along].effective_scale(frame[along])
        if scale not in ORDERED_SCALES:
            raise ValueError(
                f"along={along!r} needs an ordered dimension (ordinal, interval or ratio), but {along!r} is "
                f"{scale}. Declare it with Dim({along!r}, scale=...) if its coordinates are ordered."
            )

    # -- dimensions: kept, reduced, or down to one coordinate ---------------------------------------------
    kept = {n for n in (by, along, unit if unit_is_dim else None, *keep) if n in dims}
    for name in dims:
        if name in kept or name in spec:
            continue
        coords = frame[name].unique()
        if len(coords) > 1:
            shown = sorted(coords.tolist(), key=_sort_key)
            listed = ", ".join(repr(c) for c in shown[:5]) + (", ..." if len(shown) > 5 else "")
            raise ValueError(
                f"{outcome!r} has dimension {name!r} with {len(coords)} coordinates ({listed}), which the "
                f"question doesn't use: keep one with subset={{{name!r}: {shown[0]!r}}}, or reduce it, e.g. "
                f"reduce={{{name!r}: 'mean'}}."
            )
        frame = frame.drop(columns=name)
    remaining = [n for n in dims if n in kept]

    if role == "crossed":
        by_df = study.to_df(by)
        frame = frame.merge(by_df, on=units.key_columns(by_level), how="left")
        if isinstance(frame[by].dtype, pd.CategoricalDtype):
            frame[by] = frame[by].astype(object)
    group_cols = [by] if role == "crossed" else []

    to_reduce = [n for n in spec if n in dims]  # in the order written
    for i, name in enumerate(to_reduce):
        scale = dims[name].effective_scale(frame[name])
        keys = [*level_keys, *remaining, *to_reduce[i + 1 :], *group_cols]
        frame = reduce_dim(frame, outcome, name, spec[name], keys, scale=scale)
    for lower, upper in pairwise(path):
        keys = [*units.key_columns(upper), *remaining, *group_cols]
        frame = reduce_level(frame, outcome, lower, spec[lower], keys)

    unit_keys = (*level_keys, unit) if unit_is_dim else tuple(units.key_columns(unit_level))
    if role == "between":
        frame = frame.merge(study.to_df(by), on=units.key_columns(by_level), how="left")

    columns = [
        *unit_keys,
        *([by] if by is not None and by not in unit_keys else []),
        *([along] if along else []),
        *[k for k in keep if k in dims],
    ]
    table = frame[[*columns, outcome]].dropna().reset_index(drop=True)
    if by is not None and isinstance(table[by].dtype, pd.CategoricalDtype):
        table[by] = table[by].astype(object)
    table = table.sort_values(columns, kind="stable").reset_index(drop=True)
    if table.empty:
        raise ValueError(f"No observed values of {outcome!r} are left for this question.")

    groups: tuple = ()
    pair_list: tuple = ()
    n_per_group: dict = {}
    n_per_pair: dict = {}
    if by is not None:
        groups = _groups(study, by, role, table)
        n_per_group = {
            g: int(table.loc[table[by] == g, list(unit_keys)].drop_duplicates().shape[0]) for g in groups
        }
        if kind != "distribution":
            pair_list = _pairs(by, groups, reference, pairs)
            for a, b in pair_list:
                n_per_pair[(a, b)] = _pair_n(
                    table, unit_keys, by, along, outcome, a, b, role != "between", keep
                )

    along_coords = tuple(sorted(table[along].unique().tolist())) if along else ()
    if along is not None and len(along_coords) < 2:
        raise ValueError(
            f"along={along!r} has {len(along_coords)} coordinate left: a curve needs at least two."
        )
    scale, assumed = _outcome_scale(var)
    for name in [n for n in spec if n in dims] + list(path[:-1]):
        scale, assumed = _reduced_scale(scale, assumed, spec[name][0], var.dtype)
    design = Design(
        kind=kind,
        outcome=outcome,
        by=by,
        factor_role=role,
        by_level=by_level,
        paired=None if kind == "distribution" or by is None else role != "between",
        groups=groups,
        reference=reference,
        pairs=pair_list,
        higher_is_better=higher_is_better,
        unit=unit if unit_is_dim else unit_level,
        unit_is_dimension=unit_is_dim,
        ordered_unit=unit_is_dim,
        n_units=int(table[list(unit_keys)].drop_duplicates().shape[0]),
        n_per_group=n_per_group,
        n_per_pair=n_per_pair,
        along=along,
        along_coordinates=along_coords,
        scale=scale,
        scale_assumed=assumed,
        binary=pd.api.types.is_bool_dtype(table[outcome])
        or (var.dtype == "category" and len(var.categories or ()) == 2 and not spec),
        replicates=tuple(v.name for v in study.variables.replicates(outcome)),
    )
    return Resolved(table, tuple(unit_keys), design, tuple(definitions.values()))


def pair_table(resolved: Resolved, a: Any, b: Any) -> pd.DataFrame:
    """
    The complete cases of one pair. Paired: one row per unit (and `along` coordinate) with both values, in
    columns `a` and `b`; with `along`, only units observed in both groups at every coordinate. Independent:
    the rows of the two groups (with `along`, of the units observed at every coordinate).
    """
    design, table, keys = resolved.design, resolved.table, list(resolved.unit_keys)
    if a not in design.groups or b not in design.groups:
        raise ValueError(
            f"Pair ({a!r}, {b!r}) isn't among the levels of {design.by!r}: {list(design.groups)}."
        )
    if a == b:
        raise ValueError(f"A pair needs two different levels, got ({a!r}, {b!r}).")
    rows = table[table[design.by].isin([a, b])]
    if not design.paired:
        if design.along:
            rows = _complete_curves(rows, keys, design.along, len(design.along_coordinates))
        return rows.reset_index(drop=True)
    index = [*keys, *([design.along] if design.along else [])]
    wide = rows.pivot(index=index, columns=design.by, values=design.outcome)
    wide = wide.reindex(columns=[a, b]).dropna()
    if design.along:
        counts = wide.groupby(level=keys).size()
        complete = counts[counts == len(design.along_coordinates)].index
        wide = wide[wide.index.droplevel(design.along).isin(complete)]
    wide.columns = [a, b]
    return wide.reset_index()


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


def _apply_subset(study, frame, outcome, var, subset, definitions) -> pd.DataFrame:
    units = study.units
    keys = units.key_columns(var.level)
    for key, vals in subset.items():
        if key in var.dim_names or key in keys:
            frame = frame[match_values(frame[key], vals)]
        elif key in study.variables:
            sv = study.variables[key]
            if not sv.is_scalar:
                raise ValueError(
                    f"subset on {key!r}: it has dimensions {list(sv.dim_names)}, but `subset` filters "
                    "units with "
                    f"a variable holding one value per unit."
                )
            if sv.level not in keys:
                raise ValueError(
                    f"subset on {key!r}: it is at level {sv.level!r}, which isn't {var.level!r} or "
                    "above it, so "
                    f"it doesn't select whole {var.level} units."
                )
            values = study.to_df(key)
            on = units.key_columns(sv.level)
            frame = frame.merge(values.loc[match_values(values[key], vals), on], on=on, how="inner")
            definitions[key] = sv
        else:
            raise ValueError(
                f"subset key {key!r} is neither a dimension of {outcome!r} ({list(var.dim_names)}), a "
                "level at or "
                f"above {var.level!r} ({keys}), nor a variable."
            )
    return frame.reset_index(drop=True)


def _default_unit(units, level: str, spec: dict) -> str:
    current = level
    while current in spec:
        parents = units.parents(current)
        if len(parents) != 1:
            what = "is a root level" if not parents else f"has several parents {list(parents)}"
            hint = f", e.g. unit={parents[0]!r}" if parents else ""
            raise ValueError(
                f"`reduce` names level {current!r}, which {what}: say which units are independent{hint}."
            )
        current = parents[0]
    return current


def _upward_path(units, level: str, unit: str, outcome: str) -> tuple[str, ...]:
    if unit == level:
        return (level,)
    found = [p for p in units.paths(level, unit) if all(b in units.parents(a) for a, b in pairwise(p))]
    if not found:
        raise ValueError(
            f"unit={unit!r} isn't {outcome!r}'s level {level!r} or a level above it: the unit must "
            "group whole "
            f"{level} units."
        )
    if len(found) > 1:
        listed = "; ".join(" -> ".join(p) for p in found)
        raise ValueError(
            f"Several ways to go from {level!r} up to {unit!r}: {listed}. Reduce one level at a time."
        )
    return found[0]


def _classify_by(study, outcome, var, by, unit, unit_is_dim, unit_level, path, definitions):
    units = study.units
    if by in var.dim_names:
        if by == unit:
            raise ValueError(f"by={by!r} can't also be the question's `unit`.")
        return "dimension", None
    if by not in study.variables:
        raise ValueError(
            f"by={by!r} is neither a dimension of {outcome!r} ({list(var.dim_names)}) nor a variable of "
            "the study."
        )
    bv = study.variables[by]
    if not bv.is_scalar:
        raise ValueError(
            f"by={by!r} has dimensions {list(bv.dim_names)}: a grouping factor needs one value per unit."
        )
    if bv.dtype not in _CATEGORICAL and not (bv.dtype == "int" and bv.categories is not None):
        raise ValueError(
            f"by={by!r} is a {bv.dtype} variable without categories, not a factor with a few levels. A "
            f"comparison needs groups: a category, string or bool variable (or int with `categories`)."
        )
    definitions[by] = bv
    blevel = bv.level
    if unit_is_dim:
        raise ValueError(
            f"by={by!r} is constant within one {var.level}, but unit={unit!r} compares positions within one "
            f"{var.level}: compare a dimension of {outcome!r} instead."
        )
    if blevel == unit_level:
        return "between", blevel
    if blevel in units.ancestors(unit_level):
        raise ValueError(
            f"{by!r} is a {blevel}-level factor: all {unit_level}s of one {blevel} share it, so they aren't "
            f"independent observations of it. Compare {blevel}s: reduce={{{unit_level!r}: 'mean'}}."
        )
    if blevel in path or unit_level in units.ancestors(blevel):
        raise ValueError(
            f"{by!r} is stored at level {blevel!r}, below the unit {unit_level!r}: one {unit_level} has "
            "several "
            f"values of it. Use unit={blevel!r} to compare {blevel}s, or store {by!r} as a dimension of "
            f"{outcome!r} (a within-{unit_level} factor)."
        )
    if blevel in units.ancestors(var.level):
        return "crossed", blevel
    raise ValueError(
        f"{by!r} is at level {blevel!r}, which isn't {var.level!r} or above it: each {var.level} would "
        "relate "
        f"to several {blevel} units."
    )


def _groups(study, by, role, table) -> tuple:
    present = set(table[by].tolist())
    if role != "dimension":
        cats = study.variables[by].categories
        if cats is not None:
            return tuple(c for c in cats if c in present)
    return tuple(sorted(present, key=_sort_key))


def _pairs(by, groups, reference, pairs) -> tuple:
    if len(groups) < 2:
        raise ValueError(
            f"Only {len(groups)} level of {by!r} is left ({list(groups)}): a comparison needs at least two."
        )
    if reference is not None:
        if reference not in groups:
            raise ValueError(f"reference={reference!r} isn't among the levels of {by!r}: {list(groups)}.")
        return tuple((reference, g) for g in groups if g != reference)
    if pairs is not None:
        for pair in pairs:
            for g in pair:
                if g not in groups:
                    raise ValueError(
                        f"Group {g!r} in `pairs` isn't among the levels of {by!r}: {list(groups)}."
                    )
        return tuple(tuple(p) for p in pairs)
    return tuple(combinations(groups, 2))


def _pair_n(table, unit_keys, by, along, outcome, a, b, paired, keep=()) -> int:
    keys = list(unit_keys)
    rows = table[table[by].isin([a, b])]
    if not paired:
        if along:
            rows = _complete_curves(rows, keys, along, table[along].nunique())
        return int(rows[keys].drop_duplicates().shape[0])
    index = [*keys, *([along] if along else []), *keep]
    wide = rows.pivot(index=index, columns=by, values=outcome).reindex(columns=[a, b]).dropna()
    if along:
        counts = wide.groupby(level=keys).size()
        return int((counts == table[along].nunique()).sum())
    return len(wide)


def _complete_curves(rows: pd.DataFrame, keys: list, along: str, n_coords: int) -> pd.DataFrame:
    """Rows of the units observed at every one of the `n_coords` coordinates of `along`."""
    counts = rows.groupby(keys)[along].transform("nunique")
    return rows[counts.to_numpy() == n_coords]


def _reduced_scale(scale: str, assumed: bool, reducer: str, dtype: str) -> tuple[str, bool]:
    """The scale of reduced values: counts and proportions are ratio, slopes interval."""
    if reducer == "count" or (reducer in ("mean", "sum") and dtype == "bool"):
        return "ratio", False
    if reducer == "slope":
        return "interval", False
    return scale, assumed


def _outcome_scale(var) -> tuple[str, bool]:
    if var.scale is not None:
        return var.scale, False
    numeric = var.dtype in ("float", "int", "datetime")
    return ("interval" if numeric else "nominal"), True
