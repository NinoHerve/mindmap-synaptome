"""
The `Study` container.
"""

from __future__ import annotations

import copy as _copy
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd

from .._utils import is_arraylike, match_values
from .attachments import Attachments
from .info import StudyInfo
from .protocol import Protocol
from .reduce import parse_reduce, reduce_dim, reduce_level
from .units import UnitHierarchy
from .values import UID, VALUE, InferenceNotice, ValueStore, notify_inferred
from .variables import Variable, VariableDictionary, check_dim_coordinates

__all__ = ["Study", "concat"]


class Study:
    """
    Everything about one study that does not depend on the questions asked of
    it: identity and context (`info`), the plan (`protocol`), the units and
    their hierarchy (`units`), the data dictionary (`variables`), the
    values and `attachments`.

    Parameters
    ----------
    title: str, optional
        The study's title.

    **info
        Any other `StudyInfo` field (`investigators`, `license`, `status`, ...).

    Examples
    --------
    >>> study = Study("Weight trial", license="CC-BY-4.0")
    >>> study.add_units("subject", subjects)            # ids + group, age, sex as subject variables
    >>> study.add("weight", weights)                     # columns: subject, time, weight
    >>> study.to_df("weight", with_=["group", "age"])
    """

    def __init__(self, title: str = "Untitled study", **info: Any) -> None:
        self.info = StudyInfo(title=title, **info)
        self.protocol = Protocol()
        self.units = UnitHierarchy()
        self.variables = VariableDictionary(self.units)
        self.attachments = Attachments()
        self._values = ValueStore()
        self._wire()

    def _wire(self) -> None:
        self.units._name_check = self.variables.check_level_name
        self.variables._on_change = self._check_definition_change
        self.variables._on_remove = self._values.remove

    @property
    def title(self) -> str:
        """The study's title (`study.info.title`)."""
        return self.info.title

    @property
    def plot(self):
        """Figures of this study's values (`study.plot.box(...)`, ...); see `synaptome.plot`."""
        from ..plot import PlotAccessor

        return PlotAccessor(self)

    @property
    def protocol(self) -> Protocol:
        """The plan, including the pre-specified questions (`protocol.add_question`)."""
        return self._protocol

    @protocol.setter
    def protocol(self, protocol: Protocol) -> None:
        if not isinstance(protocol, Protocol):
            raise TypeError(f"`protocol` must be a Protocol, got {type(protocol).__name__}.")
        protocol._study = self  # its questions are rebuilt on this study
        self._protocol = protocol

    # ------------------------------------------------------------------
    # Adding data.
    # ------------------------------------------------------------------

    def add_units(
        self, level: str, data: pd.DataFrame | Sequence, create_parents: bool = False, overwrite: bool = False
    ) -> int:
        """
        Adds units to a level; every column other than unit ids becomes a scalar variable at that level
        (e.g. a subject table with `group`, `age`, `sex`). The level is created as a root level if it
        doesn't exist yet.

        Parameters
        ----------
        level: str

        data: pd.DataFrame | sequence of ids
            One row per unit: the level's id column, the parent id columns, and attribute columns.

        create_parents: bool, optional
            Create missing parent units instead of raising (default False).

        overwrite: bool, optional
            Replace attribute values already stored for these units (default False).

        Returns
        -------
        int
            Number of new units.
        """
        if level not in self.units:
            self.units.add_level(level)
        if not isinstance(data, pd.DataFrame):
            return self.units.add_units(level, data, create_parents=create_parents)

        key_cols = [c for c in self.units.key_columns(level) if c in data.columns]
        foreign = [c for c in data.columns if c in self.units and c not in key_cols]
        if foreign:
            raise ValueError(f"Column(s) {foreign} are levels that aren't above {level!r}.")
        added = self.units.add_units(level, data, create_parents=create_parents)
        inferred = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", InferenceNotice)
            for column in data.columns:
                if column not in key_cols:
                    self.add(
                        column,
                        data[[*key_cols, column]],
                        level=level,
                        overwrite=overwrite,
                        create_units=False,
                    )
        for w in caught:
            if issubclass(w.category, InferenceNotice):
                inferred.extend(w.message.variables)
            else:
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        if inferred:
            notify_inferred(
                f"Inferred definitions for {level} variables: "
                f"{'; '.join(str(self.variables[n]) for n in inferred)}. "
                f"Review them with study.variables, or define them explicitly.",
                tuple(inferred),
            )
        return added

    def add(
        self,
        name: str,
        data: Any,
        *,
        value: str | None = None,
        level: str | None = None,
        dims: Sequence[str] | None = None,
        overwrite: bool = False,
        create_units: bool | None = None,
        **ids_and_coords: Any,
    ) -> Variable:
        """
        Adds values of one variable.

        Two forms:

        - **A long table**: one row per value, with the unit id column(s), one column per dimension, and
          the values in a column named after the variable (or `value=`).
          `study.add("weight", df)` with columns `subject, time, weight`.
        - **An array for one unit**: unit ids and dimension coordinates as keywords, in axis order.
          `study.add("erp", arr, subject="s01", trial=3, time=t, channel=chs)`;
          `study.add("age", 34, subject="s01")`.

        If the variable isn't defined yet, its definition is inferred (an `InferenceNotice` shows it):
        level from the id columns (or `level=`), dimensions from the remaining columns (or `dims=`),
        dtype from the values. Once defined, every value is validated strictly against the definition.

        Parameters
        ----------
        name: str
            The variable.

        data: pd.DataFrame | array-like | scalar

        value: str, optional
            Column holding the values (default: `name`).

        level: str, optional
            Level of a new variable. Required when no id column is recognized, e.g. before any level
            exists; the level is then created.

        dims: sequence of str, optional
            Dimensions of a new variable; by default every non-id, non-value column.

        overwrite: bool, optional
            Replace values already stored at the same addresses (default False: raise).

        create_units: bool, optional
            Create units that don't exist yet, at this level and above. Default: only at levels that have
            no units at all yet (the first data mentioning a level creates its units); at levels that
            already have units, an unknown id is an error, so typos are caught.

        **ids_and_coords
            Array form only: unit ids (scalars) and dimension coordinates (1-D arrays).

        Returns
        -------
        Variable
            The variable's definition.
        """
        var = self.variables._variables.get(name)
        if var is not None and level is not None and level != var.level:
            raise ValueError(f"Variable {name!r} is defined at level {var.level!r}, not {level!r}.")

        if isinstance(data, pd.DataFrame):
            if ids_and_coords:
                raise TypeError(
                    f"Keyword(s) {sorted(ids_and_coords)} are for array input; with a table, use columns."
                )
            frame = data.reset_index(drop=True)
            value_col = value or name
            if value_col not in frame.columns:
                raise ValueError(f"No column {value_col!r} with the values of {name!r} (pass `value=`).")
        else:
            frame, value_col, level = self._array_to_frame(name, data, var, level, ids_and_coords)

        lvl = var.level if var is not None else (level or self._infer_level(frame, value_col))
        snapshot = self.units._snapshot()
        new_definition = False
        try:
            if lvl not in self.units:
                self.units.add_level(lvl)
            if lvl not in frame.columns:
                raise ValueError(f"No column {lvl!r} with the {lvl} ids of the values of {name!r}.")
            key_cols = [c for c in self.units.key_columns(lvl) if c in frame.columns]
            foreign = [c for c in frame.columns if c in self.units and c not in key_cols and c != value_col]
            if foreign:
                raise ValueError(f"Column(s) {foreign} are levels that aren't above {lvl!r}.")
            rest = [c for c in frame.columns if c not in key_cols and c != value_col]

            if var is None:
                dim_names = tuple(rest) if dims is None else tuple(dims)
                missing = [d for d in dim_names if d not in frame.columns]
                extra = [c for c in rest if c not in dim_names]
                if missing or extra:
                    raise ValueError(
                        f"Columns don't match the dimensions of {name!r}: "
                        f"missing {missing}, unexpected {extra}."
                    )
                var = Variable.infer(name, frame[value_col], level=lvl, dims=dim_names)
                new_definition = True
            else:
                if dims is not None and set(dims) != set(var.dim_names):
                    raise ValueError(
                        f"Variable {name!r} has dimensions {list(var.dim_names)}, not {list(dims)}."
                    )
                var.check_dims(rest)

            values = var.validate(frame[value_col])
            check_dim_coordinates(var, frame)
            for d in var.dim_names:
                if frame[d].isna().any():
                    raise ValueError(f"Dimension {d!r} of {name!r} has missing coordinates.")
            address = [*key_cols, *var.dim_names]
            duplicated = frame.duplicated(subset=address)
            if duplicated.any():
                example = frame.loc[duplicated.to_numpy(), address].iloc[0].to_dict()
                raise ValueError(f"The new values of {name!r} hold the same address twice, e.g. {example}.")

            if new_definition:
                self.variables.add(var)
            if create_units is None:
                # The first data mentioning a level creates its units; levels that already have units stay
                # strict, so unknown ids there are errors.
                for lv in [*self.units.ancestors(lvl), lvl]:
                    if self.units.n_units(lv) == 0 and lv in frame.columns:
                        cols = [c for c in self.units.key_columns(lv) if c in frame.columns]
                        self.units.add_units(lv, frame[cols].drop_duplicates())
            elif create_units:
                self.units.add_units(lvl, frame[key_cols], create_parents=True)
            uids = self.units.lookup(lvl, frame[key_cols])

            stored = {UID: uids}
            stored.update({d: frame[d].to_numpy() for d in var.dim_names})
            stored[VALUE] = values.astype(object) if var.dtype == "category" else values
            self._values.put(name, pd.DataFrame(stored), var.dim_names, overwrite)
        except Exception:
            self.units._restore(snapshot)
            if new_definition:
                self.variables._variables.pop(name, None)
            raise

        if new_definition:
            notify_inferred(
                f"Inferred definition for {name!r}: {var}. Review it with study.variables[{name!r}], "
                f"or define the variable explicitly.",
                (name,),
            )
        return var

    def _array_to_frame(
        self, name: str, data: Any, var: Variable | None, level: str | None, kwargs: dict
    ) -> tuple[pd.DataFrame, str, str | None]:
        """Long table from an array for one unit, given ids and coordinates as keywords."""
        known_levels = {lvl.name for lvl in self.units.levels} | {level, var.level if var else None}
        ids = {k: v for k, v in kwargs.items() if k in known_levels}
        coords = {k: v for k, v in kwargs.items() if k not in ids}

        scalars = [k for k, v in coords.items() if not is_arraylike(v)]
        if scalars:
            if level is None and var is None and len(self.units) == 0 and len(scalars) == 1 and not ids:
                level = scalars[0]  # first data in an empty study: the one scalar keyword names the level
                ids[level] = coords.pop(level)
            else:
                raise ValueError(
                    f"Keyword(s) {scalars} are neither known levels nor coordinate arrays. "
                    f"Levels: {sorted(n for n in known_levels if n)}."
                )

        arr = np.asarray(data)
        if arr.ndim != len(coords):
            raise ValueError(
                f"Values of {name!r} have {arr.ndim} axes but {len(coords)} coordinate array(s) were given "
                f"({list(coords)})."
            )
        axes = []
        for i, (dim, c) in enumerate(coords.items()):
            c = np.asarray(c)
            if c.ndim != 1 or c.shape[0] != arr.shape[i]:
                raise ValueError(
                    f"Coordinates {dim!r} have length {c.size}, "
                    f"but axis {i} of the values has length {arr.shape[i]}."
                )
            axes.append(c)
        grids = np.meshgrid(*axes, indexing="ij") if axes else []
        n = arr.size
        frame = pd.DataFrame({k: [v] * n for k, v in ids.items()})
        for dim, grid in zip(coords, grids, strict=True):
            frame[dim] = grid.ravel()
        frame[name] = arr.ravel()
        return frame, name, level

    def _infer_level(self, frame: pd.DataFrame, value_col: str) -> str:
        present = [
            lvl.name for lvl in self.units.levels if lvl.name in frame.columns and lvl.name != value_col
        ]
        if not present:
            raise ValueError("Which column identifies the units? Pass `level=` (e.g. level='subject').")
        deepest = [c for c in present if all(o == c or o in self.units.ancestors(c) for o in present)]
        if len(deepest) != 1:
            raise ValueError(f"Columns {present} name unrelated levels; pass `level=` to choose one.")
        return deepest[0]

    def _check_definition_change(self, new: Variable) -> None:
        """Called before a definition is added or replaced: stored values must still fit it."""
        if self._values.n_values(new.name) == 0:
            return
        old = self.variables._variables.get(new.name)
        if old is not None and old.level != new.level:
            raise ValueError(f"Can't move {new.name!r} to level {new.level!r}: it already has values.")
        if old is not None and set(old.dim_names) != set(new.dim_names):
            raise ValueError(f"Can't change the dimensions of {new.name!r}: it already has values.")
        stored = self._values.get(new.name)
        new.validate(stored[VALUE])
        check_dim_coordinates(new, stored)

    # ------------------------------------------------------------------
    # Reading data.
    # ------------------------------------------------------------------

    def n_values(self, name: str) -> int:
        """How many values of variable `name` are stored."""
        self.variables[name]
        return self._values.n_values(name)

    def added_at(self, name: str):
        """When values of `name` were last added (UTC), or None."""
        self.variables[name]
        return self._values.added_at.get(name)

    def first_added_at(self, name: str):
        """
        When the first values of `name` were added (UTC), or None (no values, or a file saved before this
        was recorded). Results compare it with the time their question was registered in the protocol.
        """
        self.variables[name]
        return self._values.first_added_at.get(name)

    def to_df(
        self,
        name: str,
        with_: Sequence[str] | bool | None = None,
        reduce: Mapping[str, Any] | None = None,
    ) -> pd.DataFrame:
        """
        One variable as a long table: unit id columns, dimension columns, and the values in a column named
        after the variable.

        Parameters
        ----------
        name: str

        with_: list of str | True, optional
            Other variables to join, e.g. `["group", "age"]`. Each must sit at the (result) level or above
            it, on any branch of the hierarchy, and its dimensions must be among the remaining ones (scalars
            are repeated along them). `True` joins every scalar variable at that level or above.

        reduce: dict, optional
            Reductions applied first, e.g. `{"time": "slope"}`, `{"time": ("at", 12)}` or
            `{"trial": "mean"}` (see `synaptome.study.reduce`). Dimensions are reduced first, in the
            order written (a median of means isn't a mean of medians), then unit levels from the bottom
            up. Levels reduced must be the variable's level and, optionally, the
            levels above it one by one; each is collapsed into its parent, which must be unique (for a
            crossed level, use `table(level, reduce=...)` to say which parent).

        Returns
        -------
        pd.DataFrame
        """
        var = self.variables[name]
        out = self._raw_df(name, var)
        level = var.level
        if reduce:
            spec = parse_reduce(reduce)
            path = self._reduction_chain(name, var, spec)
            self._check_spec_used(spec, [var], {path})
            out = self._reduce_frame(out, name, var, spec, path)
            level = path[-1]
        dims = [c for c in var.dim_names if c in out.columns]

        if with_ is True:
            with_ = [
                n
                for n, v in self.variables._variables.items()
                if n != name and v.is_scalar and self._is_at_or_above(v.level, level)
            ]
        for other in with_ or ():
            out = self._join(out, level, dims, other, for_=name)
        return out

    def table(
        self,
        level: str,
        variables: Sequence[str] | None = None,
        reduce: Mapping[str, Any] | None = None,
    ) -> pd.DataFrame:
        """
        A wide table with one row per unit of `level` and one column per variable.

        Parameters
        ----------
        level: str

        variables: list of str, optional
            By default every scalar variable at `level` or above. A variable with dimensions, or below
            `level`, can be listed when `reduce` brings it to one value per unit of `level`.

        reduce: dict, optional
            Reductions, e.g. `{"time": "slope"}` or `{"session": "mean", "trial": "median"}` (see
            `synaptome.study.reduce`). Every dimension of a listed variable must be reduced, and so must
            every level between the variable's level and `level` (otherwise several values would stand for
            one unit). A crossed level is collapsed into the parent on the way to `level`.

        Returns
        -------
        pd.DataFrame
        """
        self.units.level(level)
        spec = parse_reduce(reduce)
        if variables is None:
            variables = [
                n
                for n, v in self.variables._variables.items()
                if v.is_scalar and self._is_at_or_above(v.level, level)
            ]
        out = self.units.ids(level)
        paths = set()
        defs = [self.variables[n] for n in variables]
        for var in defs:
            name = var.name
            unreduced = [d for d in var.dim_names if d not in spec]
            if unreduced:
                raise ValueError(
                    f"{name!r} has dimension(s) {unreduced}: reduce them (e.g. reduce={{{unreduced[0]!r}: "
                    f"'mean'}}) to get one value per {level}, or use to_df({name!r})."
                )
            if self._is_at_or_above(var.level, level):
                path = (var.level,)
            elif level in self.units.ancestors(var.level):
                path = self.units.path(var.level, level)
                missing = [lv for lv in path[:-1] if lv not in spec]
                if missing:
                    raise ValueError(
                        f"{name!r} is at level {var.level!r}, below {level!r}: it has several values per "
                        f"{level}. Reduce level(s) {missing} (e.g. reduce={{{missing[0]!r}: 'mean'}})."
                    )
            else:
                self._not_above_error(name, var.level, level)
            paths.add(path)
            frame = self._reduce_frame(self._raw_df(name, var), name, var, spec, path)
            on = self.units.key_columns(path[-1])
            out = out.merge(frame[[*on, name]], on=on, how="left")
        self._check_spec_used(spec, defs, paths)
        return out

    # -- reading helpers -----------------------------------------------------

    def _raw_df(self, name: str, var: Variable) -> pd.DataFrame:
        stored = self._values.get(name)
        if stored.empty:
            stored = pd.DataFrame(
                {UID: pd.Series(dtype=np.int64), **{d: [] for d in var.dim_names}, VALUE: []}
            )
        out = self.units.ids(var.level).iloc[stored[UID].to_numpy(dtype=np.int64)].reset_index(drop=True)
        for d in var.dim_names:
            out[d] = stored[d].to_numpy()
        out[name] = self._output_values(var, stored[VALUE])
        return out

    def _join(self, frame: pd.DataFrame, level: str, dims: Sequence[str], other: str, for_: str):
        """
        Joins variable `other` onto `frame` (rows at `level`, with dimension columns `dims`). `other` must
        sit at `level` or above it, on any branch: each row then has exactly one value of it.
        """
        ov = self.variables[other]
        if not self._is_at_or_above(ov.level, level):
            self._not_above_error(other, ov.level, level)
        if not set(ov.dim_names) <= set(dims):
            raise ValueError(f"{other!r} has dimensions {list(ov.dim_names)} that {for_!r} doesn't have.")
        on = [*self.units.key_columns(ov.level), *ov.dim_names]
        return frame.merge(self.to_df(other), on=on, how="left")

    def _not_above_error(self, name: str, at: str, level: str):
        if self.units.paths(level, at):
            raise ValueError(
                f"{name!r} is at level {at!r}, which isn't {level!r} or above it: each {level} unit relates "
                f"to several {at} units. Reduce {name!r} to {level!r} first, or work at a lower level."
            )
        raise ValueError(
            f"{name!r} is at level {at!r}, which isn't {level!r} or above it: "
            f"the two levels are not related through the hierarchy."
        )

    def _reduction_chain(self, name: str, var: Variable, spec: dict) -> tuple[str, ...]:
        """Levels collapsed by `to_df(reduce=...)`: the variable's level and the levels above it, in turn."""
        named = [n for n in spec if n in self.units]
        chain = [var.level]
        while chain[-1] in named:
            parents = self.units.parents(chain[-1])
            if len(parents) != 1:
                what = "is a root level" if not parents else f"has several parents {list(parents)}"
                raise ValueError(
                    f"Can't reduce level {chain[-1]!r} of {name!r}: it {what}. "
                    f"Use table(level, reduce=...) to say which level to reduce to."
                )
            chain.append(parents[0])
        stray = [n for n in named if n not in chain[:-1]]
        if stray:
            raise ValueError(
                f"Can't reduce level(s) {stray} of {name!r}: only {var.level!r} and the levels directly "
                f"above it can be reduced, one after the other."
            )
        return tuple(chain)

    def _check_spec_used(self, spec: dict, defs: Sequence[Variable], paths: set) -> None:
        used = {d for v in defs for d in v.dim_names} | {lv for p in paths for lv in p[:-1]}
        unused = [n for n in spec if n not in used]
        if unused:
            names = [v.name for v in defs]
            raise ValueError(
                f"`reduce` names {unused}, which are neither dimensions nor reduced levels of {names}."
            )

    def _reduce_frame(
        self, frame: pd.DataFrame, name: str, var: Variable, spec: dict, path: tuple[str, ...]
    ) -> pd.DataFrame:
        """
        Reduces the dimensions named in `spec`, in the order written, then the levels of `path` (all but
        the last), bottom-up.
        """
        dims = list(var.dim_names)
        keys = self.units.key_columns(var.level)
        by_name = {d.name: d for d in var.dims}
        for dim in [by_name[n] for n in spec if n in by_name]:  # in the order written
            dims.remove(dim.name)
            scale = dim.effective_scale(frame[dim.name])
            frame = reduce_dim(frame, name, dim.name, spec[dim.name], [*keys, *dims], scale=scale)
        for lower, upper in pairwise(path):
            keys = self.units.key_columns(upper)
            frame = reduce_level(frame, name, lower, spec[lower], [*keys, *dims])
        return frame[[*keys, *dims, name]]

    def describe(self) -> pd.DataFrame:
        """One row per variable: level, shape, dtype, how many units have values, and missing values."""
        rows = []
        for name, var in self.variables._variables.items():
            stored = self._values.get(name)
            shape = ", ".join(f"{d}({stored[d].nunique() if d in stored else 0})" for d in var.dim_names)
            rows.append(
                {
                    "variable": name,
                    "level": var.level,
                    "dims": shape,
                    "dtype": var.dtype,
                    "measurement_unit": var.measurement_unit,
                    "units_with_values": int(stored[UID].nunique()),
                    "units_at_level": self.units.n_units(var.level),
                    "values": len(stored),
                    "missing": int(stored[VALUE].isna().sum()),
                    "inferred": var.inferred,
                }
            )
        columns = [
            "variable",
            "level",
            "dims",
            "dtype",
            "measurement_unit",
            "units_with_values",
            "units_at_level",
            "values",
            "missing",
            "inferred",
        ]
        return pd.DataFrame(rows, columns=columns)

    def _is_at_or_above(self, upper: str, lower: str) -> bool:
        return upper == lower or upper in self.units.ancestors(lower)

    @staticmethod
    def _output_values(var: Variable, values: pd.Series) -> pd.Series:
        values = values.reset_index(drop=True)
        return var.validate(values) if var.dtype == "category" else values

    # ------------------------------------------------------------------
    # Manipulating studies (each returns a new Study).
    # ------------------------------------------------------------------

    def copy(self) -> Study:
        """A deep copy: changing it never affects this study."""
        new = _copy.deepcopy(self)
        new._wire()
        return new

    def select(
        self,
        variables: str | Sequence[str] | None = None,
        units: Mapping[str, Any] | None = None,
        where: Mapping[str, Any] | None = None,
        coords: Mapping[str, Any] | None = None,
    ) -> Study:
        """
        A new study keeping only part of this one.

        Parameters
        ----------
        variables: str | list of str, optional
            Variables to keep.

        units: dict, optional
            `{level: id(s)}` -- units to keep at that level. Units below removed units are removed too.

        where: dict, optional
            `{variable: value(s)}` -- keep units of that (scalar) variable's level whose value is among
            these, e.g. `{"group": "A"}`.

        coords: dict, optional
            `{dimension: values}` -- keep these coordinates in every variable with that dimension. Values
            are a list, a single value, or a `slice(low, high)` (inclusive; either end may be None).
        """
        return self._subset(variables, units, where, coords, keep=True)

    def drop(
        self,
        variables: str | Sequence[str] | None = None,
        units: Mapping[str, Any] | None = None,
        where: Mapping[str, Any] | None = None,
        coords: Mapping[str, Any] | None = None,
    ) -> Study:
        """The complement of `select`: a new study without the given variables, units or coordinates."""
        return self._subset(variables, units, where, coords, keep=False)

    def _subset(self, variables, units, where, coords, keep: bool) -> Study:
        new = self.copy()

        if variables is not None:
            names = [variables] if isinstance(variables, str) else list(variables)
            for n in names:
                new.variables[n]
            remove = [n for n in new.variables.names if n not in names] if keep else names
            for n in remove:
                new.variables.remove(n)

        matches: dict[str, list[np.ndarray]] = {}
        for lvl, ids in (units or {}).items():
            table = new.units.ids(lvl)
            wanted = list(ids) if is_arraylike(ids) else [ids]
            unknown = [i for i in wanted if i not in set(table[lvl])]
            if unknown:
                raise KeyError(f"Unknown {lvl} id(s) {unknown}.")
            matches.setdefault(lvl, []).append(table[lvl].isin(wanted).to_numpy())
        for name, vals in (where or {}).items():
            var = new.variables[name]
            if not var.is_scalar:
                raise ValueError(
                    f"`where` needs a scalar variable; {name!r} has dimensions {list(var.dim_names)}."
                )
            stored = new._values.get(name)
            wanted = list(vals) if is_arraylike(vals) else [vals]
            hit = np.zeros(new.units.n_units(var.level), dtype=bool)
            hit[stored.loc[stored[VALUE].isin(wanted), UID].to_numpy(dtype=np.int64)] = True
            matches.setdefault(var.level, []).append(hit)
        if matches:
            if keep:
                masks = {lvl: np.logical_and.reduce(ms) for lvl, ms in matches.items()}
            else:
                masks = {lvl: ~np.logical_or.reduce(ms) for lvl, ms in matches.items()}
            remaps = new.units.keep_units(masks)
            for name, var in new.variables._variables.items():
                new._values.remap_units(name, remaps[var.level])

        for dim, vals in (coords or {}).items():
            affected = [n for n, v in new.variables._variables.items() if dim in v.dim_names]
            if not affected:
                raise KeyError(f"No variable has a dimension {dim!r}.")
            for name in affected:
                frame = new._values.get(name)
                hit = match_values(frame[dim], vals)
                new._values.replace(name, frame[hit if keep else ~hit])
        return new

    def rename(
        self, variables: Mapping[str, str] | None = None, dims: Mapping[str, str] | None = None
    ) -> Study:
        """A new study with variables and/or dimensions renamed (`{old: new}`)."""
        new = self.copy()
        defs = new.variables._variables
        for old, name in (variables or {}).items():
            renamed = replace(new.variables[old], name=name)
            if name in defs:
                raise ValueError(f"Variable {name!r} already exists.")
            without = {k: v for k, v in defs.items() if k != old}
            new.variables._variables = without
            new.variables._check_against_study(renamed)
            new.variables._variables = {
                (name if k == old else k): (
                    renamed if k == old else replace(v, replicates_of=name) if v.replicates_of == old else v
                )
                for k, v in defs.items()
            }
            defs = new.variables._variables
            new._values.rename(old, name)
        for old, name in (dims or {}).items():
            affected = [n for n, v in defs.items() if old in v.dim_names]
            if not affected:
                raise KeyError(f"No variable has a dimension {old!r}.")
            if name in self.units or name in defs:
                raise ValueError(f"Can't rename dimension {old!r} to {name!r}: that name is taken.")
            for n in affected:
                var = defs[n]
                dims_ = tuple(replace(d, name=name) if d.name == old else d for d in var.dims)
                defs[n] = replace(var, dims=dims_)
                new._values.replace(n, new._values.get(n).rename(columns={old: name}))
        return new

    # ------------------------------------------------------------------
    # Questions (thin entry points: the questions layer does the work).
    # ------------------------------------------------------------------

    def compare(
        self,
        outcome: str,
        by: str,
        *,
        reference: Any = None,
        pairs: Sequence[tuple] | None = None,
        higher_is_better: bool = True,
        subset: Mapping[str, Any] | None = None,
        reduce: Mapping[str, Any] | None = None,
        unit: str | None = None,
        title: str | None = None,
        description: str = "",
        status: str = "exploratory",
    ):
        """
        Asks a question: is `outcome` different across the levels of `by`? Returns a `Compare` question
        (no test is run). Paired or independent is read from where `by` lives: a dimension of the outcome
        is a within-unit factor (paired), a variable at the unit's level a between-unit factor
        (independent). See `synaptome.questions.Compare` for every argument.

        Examples
        --------
        >>> q = study.compare("score", by="group")
        >>> q = study.compare("error", by="method", reference="proposed", subset={"sensors": "eeg"},
        ...                   reduce={"source": "median"}, higher_is_better=False)
        >>> q.design, q.data
        """
        from ..questions import Compare

        return Compare(
            self,
            outcome,
            by=by,
            reference=reference,
            pairs=pairs,
            higher_is_better=higher_is_better,
            subset=subset,
            reduce=reduce,
            unit=unit,
            title=title,
            description=description,
            status=status,
        )

    def compare_along(
        self,
        outcome: str,
        by: str,
        along: str,
        *,
        reference: Any = None,
        pairs: Sequence[tuple] | None = None,
        higher_is_better: bool = True,
        subset: Mapping[str, Any] | None = None,
        reduce: Mapping[str, Any] | None = None,
        unit: str | None = None,
        title: str | None = None,
        description: str = "",
        status: str = "exploratory",
    ):
        """
        Asks a question about curves: does `outcome` differ across the levels of `by`, coordinate by
        coordinate along the ordered dimension `along`? Returns a `CompareAlong` question. See
        `synaptome.questions.CompareAlong`.
        """
        from ..questions import CompareAlong

        return CompareAlong(
            self,
            outcome,
            by=by,
            along=along,
            reference=reference,
            pairs=pairs,
            higher_is_better=higher_is_better,
            subset=subset,
            reduce=reduce,
            unit=unit,
            title=title,
            description=description,
            status=status,
        )

    def distribution(
        self,
        outcome: str,
        by: str | None = None,
        *,
        subset: Mapping[str, Any] | None = None,
        reduce: Mapping[str, Any] | None = None,
        unit: str | None = None,
        title: str | None = None,
        description: str = "",
        status: str = "exploratory",
    ):
        """
        Asks how `outcome` is distributed, overall or per level of `by`. Returns a `Distribution`
        question. See `synaptome.questions.Distribution`.
        """
        from ..questions import Distribution

        return Distribution(
            self,
            outcome,
            by=by,
            subset=subset,
            reduce=reduce,
            unit=unit,
            title=title,
            description=description,
            status=status,
        )

    def verify(self, result: Any) -> bool:
        """
        Whether `result` still describes this study: its question, asked again on the current data, reads
        exactly the data it read then (same `data_key`). False if the data changed, or if the question
        no longer resolves (e.g. a variable it read was removed).
        """
        from ..results import Result

        if not isinstance(result, Result):
            raise TypeError(
                f"verify() takes a result (e.g. from q.estimate(...)), got {type(result).__name__}."
            )
        try:
            question = self.question(result.question_spec)
            return question.data_key == result.data_key
        except (KeyError, ValueError, TypeError):
            return False

    def question(self, spec: Mapping[str, Any] | Any):
        """
        Rebuilds a recorded question on this study, from `Question.to_dict` output (or another question,
        e.g. one asked of an earlier version of the study).
        """
        from ..questions import Question, question_from_dict

        if isinstance(spec, Question):
            spec = spec.to_dict()
        return question_from_dict(spec, self)

    # ------------------------------------------------------------------
    # Saving.
    # ------------------------------------------------------------------

    def save(self, path, overwrite: bool = False):
        """
        Saves the study: a single zip file if `path` ends with `.syn`, a folder otherwise. See
        `synaptome.io.save`; reload with `synaptome.load`.
        """
        from ..io.syn import save

        return save(self, path, overwrite=overwrite)

    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        levels = (
            ", ".join(f"{lvl.name}({self.units.n_units(lvl.name)})" for lvl in self.units.levels) or "none"
        )
        status = f", {self.info.status}" if self.info.status else ""
        return f"Study({self.title!r}{status}; levels: {levels}; variables: {len(self.variables)})"


def _definition_key(var: Variable) -> dict:
    out = var.to_dict()
    out.pop("inferred")
    return out


def concat(studies: Sequence[Study], title: str | None = None) -> Study:
    """
    Combines several studies with compatible structures into one -- e.g. one study per site, or per batch
    of subjects. Identity, protocol and attachments come from the first study.

    Levels must have the same parents where they appear in several studies; variables defined in several
    studies must have identical definitions. The same value address in two studies is an error.
    """
    if not studies:
        raise ValueError("`studies` must contain at least one Study.")
    out = studies[0].copy()
    if title is not None:
        out.info.title = title
    for other in studies[1:]:
        for lvl in other.units.levels:
            if lvl.name in out.units and out.units.parents(lvl.name) != lvl.parents:
                raise ValueError(
                    f"Level {lvl.name!r} has parents {list(out.units.parents(lvl.name))} in one study "
                    f"and {list(lvl.parents)} in another."
                )
            out.units.add_level(lvl.name, lvl.parents, lvl.description)
        for lvl in other.units.levels:
            out.units.add_units(lvl.name, other.units.ids(lvl.name))
        for name in other.variables:
            var = other.variables[name]
            if name in out.variables:
                if _definition_key(out.variables[name]) != _definition_key(var):
                    raise ValueError(
                        f"Variable {name!r} is defined differently in the studies being combined."
                    )
            else:
                out.variables.add(var)
            had = name in out._values.first_added_at or out._values.n_values(name) > 0
            first = out._values.first_added_at.get(name)
            theirs = other._values.first_added_at.get(name)
            out.add(name, other.to_df(name), create_units=False)
            # The combined variable's data began with the earliest part; an unknown part leaves it unknown.
            known = [t for t in (first, theirs) if t is not None]
            unknown = (had and first is None) or (theirs is None and other._values.n_values(name) > 0)
            if unknown or not known:
                out._values.first_added_at.pop(name, None)
            else:
                out._values.first_added_at[name] = min(known)
    return out
