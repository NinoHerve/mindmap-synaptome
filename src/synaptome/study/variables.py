"""
The data dictionary: every variable described once, separately from its values.

A variable is either defined explicitly or inferred from its first values; from
then on every value is checked against its definition (strict validation).
"""

from __future__ import annotations

import datetime as dt
import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Any

import numpy as np
import pandas as pd

from .._utils import json_default, json_safe

__all__ = ["DIM_KINDS", "DTYPES", "KINDS", "ORIGINS", "SCALES", "Dim", "Variable", "VariableDictionary"]

DTYPES = ("float", "int", "bool", "category", "string", "datetime")
SCALES = ("nominal", "ordinal", "interval", "ratio")
KINDS = ("measured", "manipulated")
ORIGINS = ("raw", "derived")
DIM_KINDS = ("replicate", "jackknife")

_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_RESERVED = frozenset({"value"})

# Which dtypes each measurement scale can describe.
_SCALE_DTYPES = {
    "nominal": {"category", "string", "bool", "int"},
    "ordinal": {"category", "int", "float"},
    "interval": {"float", "int", "datetime"},
    "ratio": {"float", "int"},
}


def _check_name(name: str, what: str) -> str:
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ValueError(
            f"Invalid {what} name {name!r}: use letters, digits and underscores, starting with a letter."
        )
    if name in _RESERVED:
        raise ValueError(f"{name!r} is reserved and can't be used as a {what} name.")
    return name


def _check_choice(value: Any, choices: tuple[str, ...], what: str) -> None:
    if value is not None and value not in choices:
        raise ValueError(f"Unknown {what} {value!r}. Choose from {list(choices)}.")


@dataclass(frozen=True)
class Dim:
    """
    A named dimension of a variable's shape (time, frequency, channel, condition, ...).

    Attributes
    ----------
    name: str
    measurement_unit: str | None
        Measurement unit of the coordinates (`"ms"`, `"Hz"`).
    description: str
    kind: str | None
        None for an ordinary axis; `"replicate"` for the draw number of upstream bootstrap draws, or
        `"jackknife"` for the left-out unit number of jackknife values. Only a replicate variable (see
        `Variable.replicates_of`) has such a dimension.
    scale: str | None
        Scale of the coordinates: `"nominal"` (unordered: method, condition, channel codes), `"ordinal"`,
        `"interval"` or `"ratio"`. None (default) reads it from the coordinates: `"interval"` when they are
        numeric, `"nominal"` otherwise. Ordered scales need numeric coordinates (ordered labels are not
        supported yet). Questions and reducers read it: `slope` / `auc` need interval or ratio; `first` /
        `last`, `along=` and `unit=<dimension>` need ordinal or above.
    """

    name: str
    measurement_unit: str | None = None
    description: str = ""
    kind: str | None = None
    scale: str | None = None

    def __post_init__(self):
        _check_name(self.name, "dimension")
        _check_choice(self.kind, DIM_KINDS, "dimension kind")
        _check_choice(self.scale, SCALES, "dimension scale")

    def effective_scale(self, coords: Any = None) -> str:
        """
        The declared `scale`, or the default read from coordinates: `"interval"` for numbers, `"nominal"`
        otherwise (and when no coordinates are given).
        """
        if self.scale is not None:
            return self.scale
        if coords is not None and _numeric_coords(coords):
            return "interval"
        return "nominal"

    @classmethod
    def coerce(cls, value: Dim | str | Mapping) -> Dim:
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(value)
        if isinstance(value, Mapping):
            return cls(**_legacy_unit_key(value))
        raise TypeError(f"Cannot interpret {value!r} as a dimension (expected a name, a dict or a Dim).")

    def to_dict(self) -> dict:
        """The dimension as JSON-safe data."""
        return {
            "name": self.name,
            "measurement_unit": self.measurement_unit,
            "description": self.description,
            "kind": self.kind,
            "scale": self.scale,
        }


@dataclass(frozen=True)
class Variable:
    """
    The definition of one variable.

    Attributes
    ----------
    name: str
    level: str
        Unit level the variable attaches to (`"subject"`, `"trial"`, ...).
    dtype: str
        `"float"`, `"int"`, `"bool"`, `"category"`, `"string"` or `"datetime"`.
    dims: tuple[Dim, ...]
        The variable's shape: named dimensions such as time or condition. Empty for a scalar.
    description: str
    scale: str | None
        `"nominal"`, `"ordinal"`, `"interval"` or `"ratio"`; must suit `dtype`.
    measurement_unit: str | None
        Measurement unit of the values (`"kg"`, `"ms"`). Not to be confused with the statistical units of
        `study.units`.
    categories: tuple | None
        Allowed values for `category`, `string` and `int` variables. For an ordinal variable, their order
        is the ranking.
    range: tuple | None
        `(min, max)` allowed for numeric and datetime variables, inclusive; either bound may be None.
    kind: str | None
        `"measured"` or `"manipulated"` (set by the investigator).
    instrument: str | None
        How the values were obtained.
    origin: str | None
        `"raw"` or `"derived"`.
    provenance: dict
        Free record of how derived values were produced (pipeline, version, parameters, sources).
        Documentation only; must be JSON-serializable.
    replicates_of: str | None
        For a variable of resampled values (upstream bootstrap draws, jackknife values): the variable it
        replicates. It then has the same level and dimensions as that variable, plus one dimension of kind
        `"replicate"` or `"jackknife"`.
    inferred: bool
        True when the definition was inferred from data rather than written by the user.
    """

    name: str
    level: str
    dtype: str = "float"
    dims: tuple[Dim, ...] = ()
    description: str = ""
    scale: str | None = None
    measurement_unit: str | None = None
    categories: tuple | None = None
    range: tuple | None = None
    kind: str | None = None
    instrument: str | None = None
    origin: str | None = None
    provenance: dict = field(default_factory=dict)
    replicates_of: str | None = None
    inferred: bool = False

    def __post_init__(self):
        _check_name(self.name, "variable")
        if not isinstance(self.level, str) or not self.level:
            raise ValueError(f"Variable {self.name!r} needs a `level`.")
        _check_choice(self.dtype, DTYPES, "dtype")
        _check_choice(self.scale, SCALES, "scale")
        _check_choice(self.kind, KINDS, "kind")
        _check_choice(self.origin, ORIGINS, "origin")

        dims = self.dims
        if isinstance(dims, (str, Dim, Mapping)):
            dims = (dims,)
        dims = tuple(Dim.coerce(d) for d in dims)
        names = [d.name for d in dims]
        if len(set(names)) != len(names):
            raise ValueError(f"Variable {self.name!r} has duplicate dimensions {names}.")
        if self.name in names or self.level in names:
            raise ValueError(
                f"Variable {self.name!r}: a dimension can't share its name with the variable or level."
            )
        object.__setattr__(self, "dims", dims)

        if self.scale is not None and self.dtype not in _SCALE_DTYPES[self.scale]:
            raise ValueError(
                f"Variable {self.name!r}: scale {self.scale!r} doesn't suit dtype {self.dtype!r} "
                f"(allowed dtypes: {sorted(_SCALE_DTYPES[self.scale])})."
            )

        if self.categories is not None:
            if self.dtype not in ("category", "string", "int"):
                raise ValueError(
                    f"Variable {self.name!r}: `categories` only apply to category, string or int."
                )
            cats = tuple(self.categories)
            if len(set(cats)) != len(cats) or not cats:
                raise ValueError(f"Variable {self.name!r}: `categories` must be non-empty and unique.")
            object.__setattr__(self, "categories", cats)

        if self.range is not None:
            if self.dtype not in ("float", "int", "datetime"):
                raise ValueError(f"Variable {self.name!r}: `range` only applies to float, int or datetime.")
            if len(tuple(self.range)) != 2:
                raise ValueError(f"Variable {self.name!r}: `range` must be a (min, max) pair.")
            low, high = tuple(self.range)
            if self.dtype == "datetime":
                low = None if low is None else pd.Timestamp(low)
                high = None if high is None else pd.Timestamp(high)
            if low is not None and high is not None and low > high:
                raise ValueError(f"Variable {self.name!r}: range minimum {low} is above maximum {high}.")
            object.__setattr__(self, "range", (low, high))

        if not isinstance(self.provenance, dict):
            raise TypeError(f"Variable {self.name!r}: `provenance` must be a dict.")
        json.dumps(self.provenance, default=json_default)

        resampled = [d.name for d in dims if d.kind is not None]
        if self.replicates_of is None and resampled:
            raise ValueError(
                f"Variable {self.name!r} has replicate dimension(s) {resampled} but no `replicates_of`: "
                f"name the variable it replicates."
            )
        if self.replicates_of is not None:
            _check_name(self.replicates_of, "variable")
            if self.replicates_of == self.name:
                raise ValueError(f"Variable {self.name!r} can't replicate itself.")
            if len(resampled) != 1:
                raise ValueError(
                    f"Variable {self.name!r} replicates {self.replicates_of!r}, so it needs exactly one "
                    f"dimension of kind 'replicate' or 'jackknife' (got {resampled})."
                )
            if self.dtype not in ("float", "int"):
                raise ValueError(
                    f"Variable {self.name!r} replicates {self.replicates_of!r}: its dtype must be float or "
                    f"int, not {self.dtype!r}."
                )

    # ------------------------------------------------------------------

    @property
    def dim_names(self) -> tuple[str, ...]:
        """The names of the variable's dimensions, in order."""
        return tuple(d.name for d in self.dims)

    @property
    def is_scalar(self) -> bool:
        """Whether the variable has no dimension (one value per unit)."""
        return not self.dims

    @property
    def replicate_dim(self) -> Dim | None:
        """The dimension of kind `"replicate"` or `"jackknife"`, if any."""
        return next((d for d in self.dims if d.kind is not None), None)

    def check_dims(self, given: Sequence[str]) -> None:
        """Raises unless `given` names exactly this variable's dimensions."""
        given = tuple(given)
        missing = [d for d in self.dim_names if d not in given]
        extra = [d for d in given if d not in self.dim_names]
        if missing or extra:
            parts = []
            if missing:
                parts.append(f"missing dimension(s) {missing}")
            if extra:
                parts.append(f"unexpected dimension(s) {extra}")
            raise ValueError(
                f"Variable {self.name!r} has dimensions {list(self.dim_names)}: {', '.join(parts)}."
            )

    def validate(self, values: Any) -> pd.Series:
        """
        Checks values against this definition and returns them converted to the variable's storage type.
        Missing values (NaN / None) are always allowed.

        Raises
        ------
        TypeError
            Values can't be read as the variable's dtype.
        ValueError
            Values outside `categories` or `range`.
        """
        series = values if isinstance(values, pd.Series) else pd.Series(values)
        series = series.reset_index(drop=True)
        out = _CONVERTERS[self.dtype](series, self.name)

        present = out.dropna()
        if self.categories is not None and len(present):
            bad = present[~present.isin(self.categories)].unique()
            if len(bad):
                raise ValueError(
                    f"Variable {self.name!r}: value(s) {_preview(bad)} "
                    f"not in categories {list(self.categories)}."
                )
        if self.range is not None and len(present):
            low, high = self.range
            mask = pd.Series(False, index=present.index)
            if low is not None:
                mask |= present < low
            if high is not None:
                mask |= present > high
            outside = present[mask]
            if len(outside):
                raise ValueError(
                    f"Variable {self.name!r}: value(s) {_preview(outside.unique())} "
                    f"outside range [{low}, {high}]."
                )
        if self.dtype == "category":
            ordered = self.scale == "ordinal" and self.categories is not None
            categories = self.categories if self.categories is not None else sorted(present.unique(), key=str)
            out = pd.Series(pd.Categorical(out, categories=categories, ordered=ordered))
        return out

    @classmethod
    def infer(cls, name: str, values: Any, level: str, dims: Sequence = ()) -> Variable:
        """
        Builds a definition from example values: the dtype is read from the data, the scale is only set
        when it is unambiguous (nominal for categories and booleans, interval for dates), and nothing else
        is guessed. The result is marked `inferred=True`.

        Integers with missing values are only inferred as `int` when they use pandas' nullable `Int64`
        dtype: a plain column `[1, 2, NaN]` is float64 and is inferred as `float`, since whole-number
        floats can't be told apart from a float variable that happens to hold round values.
        """
        series = values if isinstance(values, pd.Series) else pd.Series(values)
        dtype = _infer_dtype(series, name)
        scale = {"bool": "nominal", "category": "nominal", "string": "nominal", "datetime": "interval"}.get(
            dtype
        )
        return cls(name=name, level=level, dtype=dtype, dims=tuple(dims), scale=scale, inferred=True)

    def to_dict(self) -> dict:
        """The definition as JSON-safe data (reload with `Variable.from_dict`)."""
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["dims"] = [d.to_dict() for d in self.dims]
        out["categories"] = list(self.categories) if self.categories is not None else None
        if self.range is not None:
            out["range"] = [v.isoformat() if isinstance(v, pd.Timestamp) else v for v in self.range]
        return json.loads(json.dumps(out, default=json_default))

    @classmethod
    def from_dict(cls, data: Mapping) -> Variable:
        data = _legacy_unit_key(data)
        data["dims"] = tuple(Dim.coerce(d) for d in data.get("dims", ()))
        for key in ("categories", "range"):
            if data.get(key) is not None:
                data[key] = tuple(data[key])
        return cls(**data)

    def __str__(self) -> str:
        shape = f"[{', '.join(self.dim_names)}]" if self.dims else ""
        unit = f" ({self.measurement_unit})" if self.measurement_unit else ""
        return f"{self.name}{shape}: {self.dtype}{unit} @ {self.level}"


ORDERED_SCALES = ("ordinal", "interval", "ratio")


def _numeric_coords(coords: Any) -> bool:
    series = coords if isinstance(coords, pd.Series) else pd.Series(coords)
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def check_dim_coordinates(var: Variable, frame: pd.DataFrame) -> None:
    """Raises when a dimension declared ordered (ordinal, interval, ratio) has non-numeric coordinates."""
    for dim in var.dims:
        if dim.scale in ORDERED_SCALES and dim.name in frame.columns and not _numeric_coords(frame[dim.name]):
            raise ValueError(
                f"Dimension {dim.name!r} of {var.name!r} is declared {dim.scale}, but its coordinates aren't "
                f"numbers. Ordered labels are not supported yet: use numbers (1, 2, 3) as coordinates, or "
                f"scale='nominal'."
            )


def _legacy_unit_key(data: Mapping) -> dict:
    """Reads the key `unit`, written before 2026-11-26, as `measurement_unit`."""
    data = dict(data)
    if "unit" in data:
        if "measurement_unit" in data:
            raise ValueError("Give `measurement_unit` only; `unit` is its former name.")
        data["measurement_unit"] = data.pop("unit")
    return data


def _check_field_names(given: Mapping) -> None:
    """Raises on names that are not editable `Variable` fields, pointing `unit` to `measurement_unit`."""
    known = {f.name for f in fields(Variable)} - {"name", "inferred"}
    unknown = sorted(set(given) - known)
    if unknown:
        hint = " The measurement unit is `measurement_unit`." if "unit" in unknown else ""
        raise TypeError(f"Unknown Variable field(s) {unknown}.{hint}")


# ---------------------------------------------------------------------------
# dtype inference and conversion.
# ---------------------------------------------------------------------------


def _preview(values, limit: int = 5) -> str:
    values = list(values)
    shown = ", ".join(repr(json_safe(v)) for v in values[:limit])
    return f"[{shown}{', ...' if len(values) > limit else ''}]"


def _non_null_types(series: pd.Series) -> set[type]:
    return {type(v) for v in series.dropna()}


def _infer_dtype(series: pd.Series, name: str) -> str:
    if isinstance(series.dtype, pd.CategoricalDtype):
        return "category"
    if pd.api.types.is_bool_dtype(series):
        return "bool"
    if pd.api.types.is_integer_dtype(series):
        return "int"
    if pd.api.types.is_float_dtype(series):
        return "float"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    types = _non_null_types(series)
    if not types:
        return "float"  # all missing: nothing to learn from
    if types <= {bool, np.bool_}:
        return "bool"
    if all(issubclass(t, (int, np.integer)) and not issubclass(t, (bool, np.bool_)) for t in types):
        return "int"
    if all(issubclass(t, (int, float, np.number)) and not issubclass(t, (bool, np.bool_)) for t in types):
        return "float"
    if types <= {str}:
        return "category"
    if all(issubclass(t, (pd.Timestamp, np.datetime64)) for t in types):
        return "datetime"
    raise TypeError(
        f"Can't infer a dtype for {name!r}: mixed value types {sorted(t.__name__ for t in types)}. "
        f"Define the variable explicitly."
    )


def _reject_non_numeric(series: pd.Series, name: str, dtype: str) -> None:
    types = _non_null_types(series)
    if pd.api.types.is_bool_dtype(series) or types & {bool, np.bool_}:
        raise TypeError(f"Variable {name!r} is {dtype}: got booleans.")
    if any(issubclass(t, str) for t in types):
        raise TypeError(f"Variable {name!r} is {dtype}: got strings.")


def _to_float(series: pd.Series, name: str) -> pd.Series:
    _reject_non_numeric(series, name, "float")
    try:
        return pd.to_numeric(series, errors="raise").astype("float64")
    except (ValueError, TypeError):
        raise TypeError(f"Variable {name!r} is float: got non-numeric values.") from None


def _to_int(series: pd.Series, name: str) -> pd.Series:
    _reject_non_numeric(series, name, "int")
    try:
        numeric = pd.to_numeric(series, errors="raise")
    except (ValueError, TypeError):
        raise TypeError(f"Variable {name!r} is int: got non-numeric values.") from None
    present = numeric.dropna()
    if len(present) and not np.all(np.mod(present.to_numpy(dtype=float), 1) == 0):
        raise TypeError(f"Variable {name!r} is int: got non-integer numbers.")
    return numeric.astype("Int64")


def _to_bool(series: pd.Series, name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean")
    if not _non_null_types(series) <= {bool, np.bool_}:
        raise TypeError(f"Variable {name!r} is bool: got non-boolean values.")
    return series.astype("boolean")


def _to_category(series: pd.Series, name: str) -> pd.Series:
    if isinstance(series.dtype, pd.CategoricalDtype):
        series = series.astype(object)
    types = _non_null_types(series)
    if not all(issubclass(t, (str, int, np.integer)) for t in types) or types & {bool, np.bool_}:
        raise TypeError(f"Variable {name!r} is category: values must be strings or integers.")
    if len({issubclass(t, str) for t in types}) > 1:
        raise TypeError(f"Variable {name!r} is category: mixed strings and integers.")
    return series.astype(object).where(series.notna(), None)


def _to_string(series: pd.Series, name: str) -> pd.Series:
    if not _non_null_types(series) <= {str}:
        raise TypeError(f"Variable {name!r} is string: got non-string values.")
    return series.astype(object).where(series.notna(), None)


def _to_datetime(series: pd.Series, name: str) -> pd.Series:
    if not pd.api.types.is_datetime64_any_dtype(series):
        allowed = (str, pd.Timestamp, np.datetime64, dt.date)
        if not all(issubclass(t, allowed) for t in _non_null_types(series)):
            raise TypeError(f"Variable {name!r} is datetime: values must be dates or ISO date strings.")
    try:
        return pd.to_datetime(series, errors="raise")
    except (ValueError, TypeError):
        raise TypeError(f"Variable {name!r} is datetime: got values that aren't dates.") from None


_CONVERTERS: dict[str, Callable[[pd.Series, str], pd.Series]] = {
    "float": _to_float,
    "int": _to_int,
    "bool": _to_bool,
    "category": _to_category,
    "string": _to_string,
    "datetime": _to_datetime,
}


def _check_replicate(replicate: Variable, target: Variable) -> None:
    """Raises unless `replicate` fits `target`: same level, same dimensions plus one replicate dimension."""
    if target.replicates_of is not None:
        raise ValueError(
            f"Variable {replicate.name!r} can't replicate {target.name!r}, which is itself a replicate "
            f"of {target.replicates_of!r}."
        )
    if replicate.level != target.level:
        raise ValueError(
            f"Variable {replicate.name!r} is at level {replicate.level!r}, but the variable it replicates, "
            f"{target.name!r}, is at level {target.level!r}."
        )
    expected = [*target.dim_names, replicate.replicate_dim.name]
    missing = [d for d in expected if d not in replicate.dim_names]
    extra = [d for d in replicate.dim_names if d not in expected]
    if missing or extra:
        raise ValueError(
            f"Variable {replicate.name!r} must have the dimensions of {target.name!r} plus "
            f"{replicate.replicate_dim.name!r}, i.e. {expected}: missing {missing}, unexpected {extra}."
        )


# ---------------------------------------------------------------------------
# The dictionary.
# ---------------------------------------------------------------------------


class VariableDictionary:
    """
    The study's data dictionary: one `Variable` per name.

    Checks definitions against the unit hierarchy: the level must exist, and names can't clash with level
    names or with other variables' dimensions (they all become columns of the same tables).
    """

    def __init__(self, units) -> None:
        self._units = units
        self._variables: dict[str, Variable] = {}
        # Set by the owning Study: checks a new or changed definition against values already stored.
        self._on_change: Callable[[Variable], None] | None = None
        self._on_remove: Callable[[str], None] | None = None

    # -- mapping interface ---------------------------------------------------

    def __getitem__(self, name: str) -> Variable:
        try:
            return self._variables[name]
        except KeyError:
            raise KeyError(f"Unknown variable {name!r}. Defined: {list(self._variables)}.") from None

    def __contains__(self, name: object) -> bool:
        return name in self._variables

    def __iter__(self) -> Iterator[str]:
        return iter(self._variables)

    def __len__(self) -> int:
        return len(self._variables)

    @property
    def names(self) -> list[str]:
        """The names of the defined variables, in definition order."""
        return list(self._variables)

    def all_dim_names(self) -> set[str]:
        """Every dimension name used by a variable."""
        return {d for v in self._variables.values() for d in v.dim_names}

    # -- editing ---------------------------------------------------------------

    def define(
        self, name: str, level: str, dtype: str = "float", dims: Sequence = (), **fields: Any
    ) -> Variable:
        """Defines a new variable (see `Variable` for the fields). Raises if the name is already defined."""
        _check_field_names(fields)
        return self.add(Variable(name=name, level=level, dtype=dtype, dims=dims, **fields))

    def add(self, variable: Variable, replace_existing: bool = False) -> Variable:
        """Adds a `Variable` definition as is (it must fit the study's levels and other variables)."""
        if variable.name in self._variables and not replace_existing:
            raise ValueError(f"Variable {variable.name!r} is already defined. Use `update` to change it.")
        self._check_against_study(variable)
        if self._on_change is not None:
            self._on_change(variable)
        self._variables[variable.name] = variable
        return variable

    def update(self, name: str, **changes: Any) -> Variable:
        """
        Changes fields of an existing definition (it is no longer marked as inferred). Replicate variables
        of `name` must still fit the new level and dimensions.
        """
        _check_field_names(changes)
        updated = replace(self[name], **changes, inferred=False)
        for dependent in self.replicates(name):
            _check_replicate(dependent, updated)
        return self.add(updated, replace_existing=True)

    def remove(self, name: str) -> None:
        """
        Removes a definition, and its values if the dictionary belongs to a study. Raises while replicate
        variables point at it: remove them first.
        """
        self[name]
        dependents = [v.name for v in self.replicates(name)]
        if dependents:
            raise ValueError(f"Can't remove {name!r}: {dependents} replicate it. Remove {dependents} first.")
        del self._variables[name]
        if self._on_remove is not None:
            self._on_remove(name)

    def replicates(self, name: str) -> list[Variable]:
        """The replicate variables of `name` (those with `replicates_of == name`)."""
        return [v for v in self._variables.values() if v.replicates_of == name]

    def _check_against_study(self, variable: Variable) -> None:
        if variable.level not in self._units:
            raise KeyError(
                f"Variable {variable.name!r} attaches to unknown level {variable.level!r}. "
                f"Levels: {[lvl.name for lvl in self._units.levels]}."
            )
        levels = {lvl.name for lvl in self._units.levels}
        if variable.name in levels:
            raise ValueError(f"Variable name {variable.name!r} is already a level name.")
        clashing = levels.intersection(variable.dim_names)
        if clashing:
            raise ValueError(f"Variable {variable.name!r}: dimension(s) {sorted(clashing)} are level names.")
        others = {n: v for n, v in self._variables.items() if n != variable.name}
        if variable.name in {d for v in others.values() for d in v.dim_names}:
            raise ValueError(f"Variable name {variable.name!r} is already a dimension of another variable.")
        clashing = set(others).intersection(variable.dim_names)
        if clashing:
            raise ValueError(
                f"Variable {variable.name!r}: dimension(s) {sorted(clashing)} are variable names."
            )
        if variable.replicates_of is not None:
            target = others.get(variable.replicates_of)
            if target is None:
                raise KeyError(
                    f"Variable {variable.name!r} replicates unknown variable {variable.replicates_of!r}. "
                    f"Define {variable.replicates_of!r} first."
                )
            _check_replicate(variable, target)

    def check_level_name(self, name: str) -> None:
        """Raises if a new level would clash with a variable or dimension name."""
        if name in self._variables:
            raise ValueError(f"Level name {name!r} is already a variable name.")
        if name in self.all_dim_names():
            raise ValueError(f"Level name {name!r} is already a dimension name.")

    # -- views -----------------------------------------------------------------

    def to_frame(self) -> pd.DataFrame:
        """The dictionary as a table, one row per variable."""
        columns = [
            "name",
            "level",
            "dtype",
            "dims",
            "measurement_unit",
            "scale",
            "kind",
            "origin",
            "replicates_of",
            "inferred",
            "description",
        ]
        rows = [
            {**{c: getattr(v, c) for c in columns if c != "dims"}, "dims": ", ".join(v.dim_names)}
            for v in self._variables.values()
        ]
        return pd.DataFrame(rows, columns=columns)

    def to_list(self) -> list[dict]:
        """Every definition as JSON-safe data, in order."""
        return [v.to_dict() for v in self._variables.values()]

    def load_list(self, data: Sequence[Mapping]) -> None:
        """Adds definitions from `to_list` output."""
        for item in data:
            self.add(Variable.from_dict(item))

    def __repr__(self) -> str:
        if not self._variables:
            return "VariableDictionary(empty)"
        return "VariableDictionary\n" + "\n".join(f"  {v}" for v in self._variables.values())
