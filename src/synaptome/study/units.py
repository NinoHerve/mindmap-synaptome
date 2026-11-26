"""
Units and their hierarchy: who or what is studied, and how units nest or cross.

A **level** (subject, session, trial, ...) has zero, one or several parent
levels. One parent nests (`site > subject > session`); several parents cross
(`trial < subject * stimulus`: each trial belongs to one subject and one
stimulus). Levels therefore form a directed graph without cycles.

Each level holds its **units**. A unit is identified by its own id *plus* the
ids of all its ancestors, so ids may repeat under different parents (trial
`1` of every subject) and are stored exactly as given.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd

__all__ = ["Level", "UnitHierarchy"]

_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
RESERVED_NAMES = frozenset({"value"})
_PARENT_PREFIX = "_parent__"


def _check_name(name: str) -> str:
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ValueError(
            f"Invalid level name {name!r}: use letters, digits and underscores, starting with a letter."
        )
    if name in RESERVED_NAMES:
        raise ValueError(f"{name!r} is reserved and can't be used as a level name.")
    return name


@dataclass(frozen=True)
class Level:
    """A level of the unit hierarchy."""

    name: str
    parents: tuple[str, ...] = ()
    description: str = ""

    def to_dict(self) -> dict:
        """The level as JSON-safe data."""
        return {"name": self.name, "parents": list(self.parents), "description": self.description}

    @classmethod
    def from_dict(cls, data: dict) -> Level:
        return cls(
            name=data["name"], parents=tuple(data.get("parents", ())), description=data.get("description", "")
        )


def _normalize_ids(values: pd.Series, column: str) -> pd.Series:
    """Unit ids must be all integers or all strings; integral floats (e.g. after NaNs) become ints."""
    if values.isna().any():
        raise ValueError(f"Column {column!r} has missing unit ids.")
    if pd.api.types.is_bool_dtype(values):
        raise TypeError(f"Unit ids in {column!r} must be integers or strings, not booleans.")
    if pd.api.types.is_integer_dtype(values):
        return values.astype("int64")
    if pd.api.types.is_float_dtype(values):
        if not np.all(np.mod(values.to_numpy(), 1) == 0):
            raise TypeError(f"Unit ids in {column!r} must be integers or strings, got non-integer numbers.")
        return values.astype("int64")
    kinds = {type(v) for v in values}
    if kinds <= {str}:
        return values.astype(object)
    if all(issubclass(k, (int, np.integer)) and not issubclass(k, (bool, np.bool_)) for k in kinds):
        return values.astype("int64")
    raise TypeError(
        f"Unit ids in {column!r} must be all integers or all strings "
        f"(got {sorted(k.__name__ for k in kinds)})."
    )


def _id_kind(values: pd.Series) -> str:
    return "int" if pd.api.types.is_integer_dtype(values) else "str"


class UnitHierarchy:
    """
    The levels of a study and the units at each level.

    Examples
    --------
    >>> units = UnitHierarchy()
    >>> units.define("site > subject > session")
    >>> units.add_units("session", df_with_site_subject_session_columns, create_parents=True)
    """

    def __init__(self) -> None:
        self._levels: dict[str, Level] = {}
        self._tables: dict[str, pd.DataFrame] = {}
        # Set by the owning Study: raises if a new level name clashes with a variable or dimension.
        self._name_check: Callable[[str], None] | None = None

    # ------------------------------------------------------------------
    # Levels.
    # ------------------------------------------------------------------

    def add_level(self, name: str, parents: str | Sequence[str] = (), description: str = "") -> Level:
        """
        Adds a level, or adds parents to an existing level that has no units yet.

        Parameters
        ----------
        name: str
            Level name; also the column name of its ids in tables.

        parents: str | sequence of str, optional
            Existing parent levels. Several parents mean the level is crossed.

        description: str, optional
        """
        _check_name(name)
        parents = (parents,) if isinstance(parents, str) else tuple(parents)
        for p in parents:
            if p not in self._levels:
                raise KeyError(f"Unknown parent level {p!r}. Define it first.")
            if p == name or name in self.ancestors(p):
                raise ValueError(f"Making {p!r} a parent of {name!r} would create a cycle.")

        existing = self._levels.get(name)
        if existing is None and self._name_check is not None:
            self._name_check(name)
        if existing is None:
            level = Level(name, tuple(dict.fromkeys(parents)), description)
            self._tables[name] = self._empty_table(level)
        else:
            new_parents = tuple(p for p in parents if p not in existing.parents)
            affected = (name, *self.descendants(name)) if new_parents else ()
            with_units = [n for n in affected if self.n_units(n)]
            if with_units:
                raise ValueError(
                    f"Can't add parents to level {name!r}: it changes how units of {with_units} are "
                    f"identified, and they already have units."
                )
            level = Level(name, existing.parents + new_parents, description or existing.description)
        self._levels[name] = level
        if existing is not None:
            for n in affected:  # key columns changed: rebuild the (empty) tables
                self._tables[n] = self._empty_table(self._levels[n])
        return level

    def define(self, expression: str) -> list[Level]:
        """
        Declares levels with a shorthand expression.

        - `"subject"`: a root level.
        - `"site > subject > session"`: nesting, from top to bottom.
        - `"trial < subject * stimulus"`: `trial` under both `subject` and `stimulus` (crossing). Written
          top-down, the same is `"subject * stimulus > trial"`.

        `>` and `<` can't be mixed in one expression. Levels that already exist are reused.

        Returns
        -------
        list[Level]
            Every level named in the expression, as now defined.
        """
        if not isinstance(expression, str) or not expression.strip():
            raise ValueError("The level expression must be a non-empty string.")
        if ">" in expression and "<" in expression:
            raise ValueError(f"Can't mix '>' and '<' in one expression: {expression!r}.")
        separator = "<" if "<" in expression else ">"
        groups = [[n.strip() for n in part.split("*")] for part in expression.split(separator)]
        if any(not n for group in groups for n in group):
            raise ValueError(f"Malformed level expression: {expression!r}.")
        if separator == "<":
            groups.reverse()

        for name in groups[0]:
            self.add_level(name)
        for upper, lower in pairwise(groups):
            for name in lower:
                self.add_level(name, parents=upper)
        return [self._levels[n] for n in dict.fromkeys(n for g in groups for n in g)]

    @property
    def levels(self) -> tuple[Level, ...]:
        """All levels, parents before children."""
        return tuple(self._levels[n] for n in self._topological_order())

    def level(self, name: str) -> Level:
        """The `Level` named `name`."""
        try:
            return self._levels[name]
        except KeyError:
            raise KeyError(f"Unknown level {name!r}. Defined levels: {list(self._levels)}.") from None

    def __contains__(self, name: object) -> bool:
        return name in self._levels

    def __len__(self) -> int:
        return len(self._levels)

    def parents(self, name: str) -> tuple[str, ...]:
        """The parent levels of `name`."""
        return self.level(name).parents

    def children(self, name: str) -> tuple[str, ...]:
        """The levels whose parents include `name`."""
        self.level(name)
        return tuple(n for n in self._topological_order() if name in self._levels[n].parents)

    def roots(self) -> tuple[str, ...]:
        """The levels without parents."""
        return tuple(n for n in self._topological_order() if not self._levels[n].parents)

    def ancestors(self, name: str) -> tuple[str, ...]:
        """Every level above `name`, top-down."""
        seen: set[str] = set()
        stack = list(self.level(name).parents)
        while stack:
            p = stack.pop()
            if p not in seen:
                seen.add(p)
                stack.extend(self._levels[p].parents)
        return tuple(n for n in self._topological_order() if n in seen)

    def descendants(self, name: str) -> tuple[str, ...]:
        """Every level below `name`, top-down."""
        self.level(name)
        return tuple(n for n in self._topological_order() if name in self.ancestors(n))

    def key_columns(self, name: str) -> list[str]:
        """Columns identifying a unit of `name`: its ancestors' ids, top-down, then its own id."""
        return [*self.ancestors(name), name]

    def _topological_order(self) -> list[str]:
        order: list[str] = []
        placed: set[str] = set()
        remaining = list(self._levels)
        while remaining:
            for n in remaining:
                if all(p in placed for p in self._levels[n].parents):
                    order.append(n)
                    placed.add(n)
                    remaining.remove(n)
                    break
        return order

    # ------------------------------------------------------------------
    # Paths between levels.
    # ------------------------------------------------------------------

    def paths(self, source: str, target: str) -> list[tuple[str, ...]]:
        """
        Every way to relate units of `source` to units of `target` through the hierarchy.

        A path goes down from `source` to some level below both (possibly `source` itself), then up to
        `target`. Going up only (`session -> subject`) maps each unit to exactly one target unit. Going down
        then up (`subject -> trial -> stimulus`) relates units through their shared children, as in crossed
        designs. Paths never visit a level twice.
        """
        self.level(source)
        self.level(target)
        if source == target:
            return [(source,)]

        def walk(start: str, step) -> list[list[str]]:
            out, stack = [], [[start]]
            while stack:
                path = stack.pop()
                out.append(path)
                stack.extend([*path, n] for n in step(path[-1]) if n not in path)
            return out

        found = []
        for down in walk(source, self.children):
            for up in walk(down[-1], self.parents):
                if up[-1] != target:
                    continue
                path = down + up[1:]
                if len(set(path)) == len(path):
                    found.append(tuple(path))
        return sorted(set(found), key=lambda p: (len(p), p))

    def path(self, source: str, target: str) -> tuple[str, ...]:
        """The unique path from `source` to `target`; raises if there is none or several."""
        found = self.paths(source, target)
        if not found:
            raise ValueError(f"Levels {source!r} and {target!r} are not related through the hierarchy.")
        if len(found) > 1:
            listed = "; ".join(" -> ".join(p) for p in found)
            raise ValueError(
                f"Several ways to relate {source!r} to {target!r}: {listed}. Choose one explicitly."
            )
        return found[0]

    # ------------------------------------------------------------------
    # Units.
    # ------------------------------------------------------------------

    def _empty_table(self, level: Level) -> pd.DataFrame:
        columns = [*self._ancestors_of(level), level.name] + [_PARENT_PREFIX + p for p in level.parents]
        return pd.DataFrame({c: pd.Series(dtype=object) for c in columns})

    def _ancestors_of(self, level: Level) -> list[str]:
        seen: set[str] = set()
        stack = list(level.parents)
        while stack:
            p = stack.pop()
            if p not in seen:
                seen.add(p)
                stack.extend(self._levels[p].parents)
        return [n for n in self._topological_order() if n in seen]

    def n_units(self, name: str) -> int:
        """How many units the level `name` has."""
        self.level(name)
        return len(self._tables[name])

    def ids(self, name: str) -> pd.DataFrame:
        """The units of `name`, one row each, identified by their key columns (see `key_columns`)."""
        self.level(name)
        return self._tables[name][self.key_columns(name)].copy()

    def add_units(self, name: str, data: pd.DataFrame | Iterable, create_parents: bool = False) -> int:
        """
        Adds units to a level. Units that already exist are skipped, so the same table can be passed again.

        Parameters
        ----------
        name: str
            The level.

        data: pd.DataFrame | iterable of ids
            A table with a column named after the level (the ids) and, for each parent level, a column with
            the parent ids -- plus ancestor columns where parent ids alone are ambiguous. Other columns are
            ignored. For a root level, a plain list of ids is accepted too.

        create_parents: bool, optional
            Create missing parent units from the same table instead of raising (default False, so a typo in
            a parent id can't silently create a new parent).

        Returns
        -------
        int
            Number of units added.
        """
        level = self.level(name)
        if not isinstance(data, pd.DataFrame):
            data = pd.DataFrame({name: list(data)})
        if name not in data.columns:
            raise ValueError(f"Missing column {name!r} with the {name} ids.")
        data = data.reset_index(drop=True)

        key = pd.DataFrame({name: _normalize_ids(data[name], name)})
        for parent in level.parents:
            if parent not in data.columns:
                raise ValueError(f"Missing column {parent!r}: every {name} must name its {parent}.")
            parent_cols = [c for c in self.key_columns(parent) if c in data.columns]
            if create_parents:
                self.add_units(parent, data[parent_cols].drop_duplicates(), create_parents=True)
            parent_uid = self.lookup(parent, data[parent_cols])
            parent_keys = (
                self._tables[parent][self.key_columns(parent)].iloc[parent_uid].reset_index(drop=True)
            )
            for col in parent_keys.columns:
                if col in key.columns and col != name:
                    if not (key[col].to_numpy() == parent_keys[col].to_numpy()).all():
                        raise ValueError(
                            f"Inconsistent {col!r} for some {name} units: their parents disagree."
                        )
                else:
                    key[col] = parent_keys[col].to_numpy()
            key[_PARENT_PREFIX + parent] = parent_uid

        key_cols = self.key_columns(name)
        key = key[key_cols + [_PARENT_PREFIX + p for p in level.parents]].drop_duplicates(subset=key_cols)

        table = self._tables[name]
        if len(table):
            if _id_kind(table[name]) != _id_kind(key[name]):
                raise TypeError(f"{name} ids are {_id_kind(table[name])}s, got {_id_kind(key[name])}s.")
            known = key[key_cols].merge(table[key_cols], how="left", indicator=True)["_merge"] == "both"
            key = key[~known.to_numpy()]
        if key.empty:
            return 0
        self._tables[name] = key if table.empty else pd.concat([table, key], ignore_index=True)
        self._tables[name] = self._tables[name].reset_index(drop=True)
        return len(key)

    def lookup(self, name: str, data: pd.DataFrame) -> np.ndarray:
        """
        Finds the units of `name` that the rows of `data` refer to.

        `data` must have the level's id column, plus enough ancestor columns to make each row point to
        exactly one unit (for trial `1` of several subjects, the `subject` column).

        Returns
        -------
        np.ndarray of int
            One internal unit index per row of `data`.

        Raises
        ------
        KeyError
            Some rows refer to units that don't exist.
        ValueError
            Some rows match several units: more ancestor columns are needed.
        """
        self.level(name)
        if name not in data.columns:
            raise ValueError(f"Missing column {name!r} with the {name} ids.")
        cols = [c for c in self.key_columns(name) if c in data.columns]
        table = self._tables[name]
        query = pd.DataFrame({c: _normalize_ids(data[c].reset_index(drop=True), c) for c in cols})
        if len(table):
            for c in cols:
                if _id_kind(table[c]) != _id_kind(query[c]):
                    raise TypeError(f"{c} ids are {_id_kind(table[c])}s, got {_id_kind(query[c])}s.")
        query["_row"] = np.arange(len(query))

        candidates = table[cols].reset_index(names="_uid").astype({c: query[c].dtype for c in cols})
        matched = query.merge(candidates, on=cols, how="left")
        missing = matched[matched["_uid"].isna()]
        if len(missing):
            examples = missing[cols].drop_duplicates().head(5).to_dict("records")
            raise KeyError(f"{len(missing)} row(s) refer to unknown {name} units, e.g. {examples}.")
        counts = matched.groupby("_row").size()
        if (counts > 1).any():
            extra = [c for c in self.key_columns(name) if c not in cols]
            example = query.loc[counts[counts > 1].index[0], cols].to_dict()
            raise ValueError(
                f"{name} ids are ambiguous: {example} matches several units. "
                f"Add column(s) {extra} to tell them apart."
            )
        return matched.sort_values("_row")["_uid"].to_numpy(dtype=np.int64)

    def map_units(self, source: str, target: str) -> pd.DataFrame:
        """
        Pairs of related units along the unique path from `source` to `target` (see `path`).

        Returns
        -------
        pd.DataFrame
            Columns `source` and `target`: internal unit indices, one row per related pair. Going up gives
            exactly one row per source unit; going through shared children can give several.
        """
        steps = self.path(source, target)
        pairs = pd.DataFrame(
            {"source": np.arange(self.n_units(source)), "_at": np.arange(self.n_units(source))}
        )
        for here, there in pairwise(steps):
            if there in self._levels[here].parents:
                links = self._tables[here][_PARENT_PREFIX + there].to_numpy(dtype=np.int64)
                pairs["_at"] = links[pairs["_at"].to_numpy(dtype=np.int64)]
            else:
                child_links = self._tables[there][_PARENT_PREFIX + here].to_numpy(dtype=np.int64)
                children = pd.DataFrame({"_at": child_links, "_next": np.arange(len(child_links))})
                pairs = pairs.merge(children, on="_at").drop(columns="_at").rename(columns={"_next": "_at"})
        pairs = pairs.rename(columns={"_at": "target"}).drop_duplicates()
        return pairs.astype("int64").sort_values(["source", "target"]).reset_index(drop=True)

    def keep_units(self, masks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """
        Keeps only some units, in place. A unit is removed when its mask entry is False or when any of its
        parents is removed; levels without a mask keep every unit whose parents are kept.

        Returns
        -------
        dict[str, np.ndarray]
            Per level, the new internal index of every old unit (-1 when removed), to remap stored values.
        """
        remaps: dict[str, np.ndarray] = {}
        for name in self._topological_order():
            table = self._tables[name]
            keep = (
                np.ones(len(table), dtype=bool) if name not in masks else np.asarray(masks[name], dtype=bool)
            )
            if keep.shape != (len(table),):
                raise ValueError(f"Mask for {name!r} has {keep.size} entries for {len(table)} units.")
            for p in self._levels[name].parents:
                links = table[_PARENT_PREFIX + p].to_numpy(dtype=np.int64)
                keep &= remaps[p][links] >= 0
            new_index = np.full(len(table), -1, dtype=np.int64)
            new_index[keep] = np.arange(int(keep.sum()))
            new_table = table[keep].reset_index(drop=True)
            for p in self._levels[name].parents:
                col = _PARENT_PREFIX + p
                new_table[col] = remaps[p][new_table[col].to_numpy(dtype=np.int64)]
            self._tables[name] = new_table
            remaps[name] = new_index
        return remaps

    def _snapshot(self) -> tuple[dict, dict]:
        return dict(self._levels), dict(self._tables)

    def _restore(self, snapshot: tuple[dict, dict]) -> None:
        self._levels, self._tables = dict(snapshot[0]), dict(snapshot[1])

    # ------------------------------------------------------------------
    # Display / serialization.
    # ------------------------------------------------------------------

    def levels_to_list(self) -> list[dict]:
        """Every level as JSON-safe data, parents before children."""
        return [lvl.to_dict() for lvl in self.levels]

    def __repr__(self) -> str:
        if not self._levels:
            return "UnitHierarchy(no levels)"
        lines = ["UnitHierarchy"]
        for lvl in self.levels:
            under = f" < {' * '.join(lvl.parents)}" if lvl.parents else ""
            lines.append(f"  {lvl.name}{under}: {self.n_units(lvl.name)} units")
        return "\n".join(lines)
