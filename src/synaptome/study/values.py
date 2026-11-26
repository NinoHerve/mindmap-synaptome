"""
Storage of observed values, one long table per variable.

Each table has one row per address: the internal index of the unit (`_uid`,
at the variable's level), one column per dimension, and the value (`value`).
Unit ids are not repeated here; they live in the unit hierarchy and are
joined back on demand.
"""

from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import pandas as pd

__all__ = ["InferenceNotice", "ValueStore"]

UID = "_uid"
VALUE = "value"


class InferenceNotice(UserWarning):
    """
    Emitted when synaptome infers a variable definition from data. Silence it with
    `warnings.simplefilter("ignore", synaptome.InferenceNotice)`.

    `variables` holds the names of the variables whose definitions were inferred.
    """

    def __init__(self, message: str, variables: tuple[str, ...] = ()):
        super().__init__(message)
        self.variables = tuple(variables)


def notify_inferred(message: str, variables: tuple[str, ...]) -> None:
    warnings.warn(InferenceNotice(message, variables), stacklevel=3)


class ValueStore:
    """Per-variable long tables, plus when each variable first and last received values."""

    def __init__(self) -> None:
        self._frames: dict[str, pd.DataFrame] = {}
        self.added_at: dict[str, dt.datetime] = {}
        self.first_added_at: dict[str, dt.datetime] = {}

    def __contains__(self, name: object) -> bool:
        return name in self._frames

    def get(self, name: str) -> pd.DataFrame:
        """The stored table of `name` (empty if it has no values). Do not modify it in place."""
        return self._frames.get(name, pd.DataFrame({UID: pd.Series(dtype=np.int64), VALUE: []}))

    def n_values(self, name: str) -> int:
        return len(self._frames.get(name, ()))

    def put(self, name: str, frame: pd.DataFrame, dims: tuple[str, ...], overwrite: bool) -> int:
        """
        Adds rows `[_uid, *dims, value]`. Addresses already stored raise unless `overwrite`, in which case
        the stored rows at those addresses are replaced.

        Returns
        -------
        int
            Number of rows written.
        """
        keys = [UID, *dims]
        duplicated = frame.duplicated(subset=keys)
        if duplicated.any():
            example = frame.loc[duplicated.to_numpy(), keys].iloc[0].to_dict()
            raise ValueError(f"The new values hold the same address twice, e.g. {example}.")

        existing = self._frames.get(name)
        if existing is not None and len(existing):
            overlap = existing[keys].merge(frame[keys], how="left", indicator=True)["_merge"] == "both"
            if overlap.any():
                if not overwrite:
                    raise ValueError(
                        f"{int(overlap.sum())} value(s) of {name!r} are already stored at these addresses. "
                        f"Pass overwrite=True to replace them."
                    )
                existing = existing[~overlap.to_numpy()]
            frame = pd.concat([existing, frame], ignore_index=True)
        self._frames[name] = frame.reset_index(drop=True)
        now = dt.datetime.now(dt.timezone.utc)
        self.added_at[name] = now
        self.first_added_at.setdefault(name, now)
        return len(frame)

    def replace(self, name: str, frame: pd.DataFrame) -> None:
        """Replaces the whole table (used by select / drop / rename); keeps `added_at` / `first_added_at`."""
        self._frames[name] = frame.reset_index(drop=True)

    def remove(self, name: str) -> None:
        self._frames.pop(name, None)
        self.added_at.pop(name, None)
        self.first_added_at.pop(name, None)

    def rename(self, old: str, new: str) -> None:
        if old in self._frames:
            self._frames[new] = self._frames.pop(old)
        if old in self.added_at:
            self.added_at[new] = self.added_at.pop(old)
        if old in self.first_added_at:
            self.first_added_at[new] = self.first_added_at.pop(old)

    def remap_units(self, name: str, remap: np.ndarray) -> None:
        """Applies new unit indices (from `UnitHierarchy.keep_units`); rows of removed units are dropped."""
        frame = self._frames.get(name)
        if frame is None or frame.empty:
            return
        new_uid = remap[frame[UID].to_numpy(dtype=np.int64)]
        frame = frame[new_uid >= 0].copy()
        frame[UID] = new_uid[new_uid >= 0]
        self._frames[name] = frame.reset_index(drop=True)
