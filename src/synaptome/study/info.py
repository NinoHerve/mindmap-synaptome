"""
Identity and context of a study: who runs it, when, under which approvals.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field, fields
from typing import Any

from .._utils import json_default

__all__ = ["STUDY_STATUSES", "Person", "StudyInfo"]

STUDY_STATUSES = ("planned", "ongoing", "completed", "terminated")


@dataclass
class Person:
    """An investigator or contributor."""

    name: str
    affiliation: str | None = None
    orcid: str | None = None
    role: str | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("A person needs a non-empty `name`.")

    @classmethod
    def coerce(cls, value: Person | str | dict) -> Person:
        """Accepts a `Person`, a bare name, or a dict of `Person` fields."""
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(name=value)
        if isinstance(value, dict):
            return cls(**value)
        raise TypeError(f"Cannot interpret {value!r} as a Person (expected a name, a dict or a Person).")

    def to_dict(self) -> dict:
        """The person as JSON-safe data."""
        return {f.name: getattr(self, f.name) for f in fields(self)}


def _to_date(value: Any) -> dt.date | None:
    if value is None or (isinstance(value, dt.date) and not isinstance(value, dt.datetime)):
        return value
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, str):
        return dt.date.fromisoformat(value)
    raise TypeError(f"Expected a date or an ISO date string (YYYY-MM-DD), got {value!r}.")


def _to_str_list(value: Any, name: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    items = list(value)
    if not all(isinstance(v, str) for v in items):
        raise TypeError(f"`{name}` must be a string or a list of strings.")
    return items


@dataclass
class StudyInfo:
    """
    Identity and context of a study. Every field is optional except the
    title; assigning a field (directly or via `update`) validates it.

    Attributes
    ----------
    title: str
    description: str
    investigators: list[Person]
        Accepts names, dicts of `Person` fields, or `Person` objects.
    institutions, funding, keywords: list[str]
    start_date, end_date: datetime.date | None
        Accept ISO strings ("2026-01-31").
    ethics: str | None
        Committee and approval identifier.
    registration: str | None
        Registry or pre-registration identifier (e.g. "NCT01234567", an OSF link).
    license: str | None
        Data license (e.g. "CC-BY-4.0").
    status: str | None
        One of "planned", "ongoing", "completed", "terminated".
    extra: dict
        Anything else; must be JSON-serializable.
    """

    title: str = "Untitled study"
    description: str = ""
    investigators: list[Person] = field(default_factory=list)
    institutions: list[str] = field(default_factory=list)
    start_date: dt.date | None = None
    end_date: dt.date | None = None
    funding: list[str] = field(default_factory=list)
    ethics: str | None = None
    registration: str | None = None
    license: str | None = None
    status: str | None = None
    keywords: list[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, self._normalize(name, value))
        if name in ("start_date", "end_date"):
            start, end = getattr(self, "start_date", None), getattr(self, "end_date", None)
            if start is not None and end is not None and end < start:
                raise ValueError(f"end_date ({end}) is before start_date ({start}).")

    @staticmethod
    def _normalize(name: str, value: Any) -> Any:
        if name == "title":
            if not isinstance(value, str) or not value.strip():
                raise ValueError("`title` must be a non-empty string.")
            return value
        if name == "investigators":
            return [
                Person.coerce(v)
                for v in (
                    [] if value is None else [value] if isinstance(value, (str, dict, Person)) else value
                )
            ]
        if name in ("institutions", "funding", "keywords"):
            return _to_str_list(value, name)
        if name in ("start_date", "end_date"):
            return _to_date(value)
        if name == "status" and value is not None and value not in STUDY_STATUSES:
            raise ValueError(f"Unknown status {value!r}. Choose from {list(STUDY_STATUSES)}.")
        if name == "extra":
            value = {} if value is None else value
            if not isinstance(value, dict):
                raise TypeError("`extra` must be a dict.")
            json.dumps(value, default=json_default)  # fail now, not at save time
        return value

    def update(self, **kwargs: Any) -> StudyInfo:
        """Sets several fields at once. Unknown names raise (put free-form entries in `extra`)."""
        known = {f.name for f in fields(self)}
        unknown = sorted(set(kwargs) - known)
        if unknown:
            raise TypeError(f"Unknown StudyInfo field(s) {unknown}. Use `extra={{...}}` for anything else.")
        for name, value in kwargs.items():
            setattr(self, name, value)
        return self

    def to_dict(self) -> dict:
        """The study's identity as JSON-safe data."""
        out = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name == "investigators":
                value = [p.to_dict() for p in value]
            elif isinstance(value, dt.date):
                value = value.isoformat()
            elif isinstance(value, list):
                value = list(value)
            out[f.name] = value
        return out

    @classmethod
    def from_dict(cls, data: dict) -> StudyInfo:
        return cls(**data)
