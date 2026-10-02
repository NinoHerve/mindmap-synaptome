"""
The protocol: what was planned before data collection.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

__all__ = ["Arm", "Protocol"]


@dataclass
class Arm:
    """A group / arm / condition foreseen by the protocol."""

    name: str
    description: str = ""

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("An arm needs a non-empty `name`.")

    @classmethod
    def coerce(cls, value: Arm | str | dict) -> Arm:
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(name=value)
        if isinstance(value, dict):
            return cls(**value)
        raise TypeError(f"Cannot interpret {value!r} as an Arm (expected a name, a dict or an Arm).")

    def to_dict(self) -> dict:
        return {"name": self.name, "description": self.description}


def _str_list(value: Any, name: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    items = list(value)
    if not all(isinstance(v, str) for v in items):
        raise TypeError(f"`{name}` must be a string or a list of strings.")
    return items


@dataclass
class Protocol:
    """
    What was planned, fixed before data collection. Descriptive: nothing here
    is used to address data. Pre-specified analyses are attached to the study
    separately (see `Analysis`).

    Attributes
    ----------
    arms: list[Arm]
        Groups / arms / conditions; accepts names, dicts or `Arm` objects.
        Names must be unique.
    assignment: str | None
        How units are assigned to arms (e.g. "block randomization, 1:1").
    inclusion, exclusion: list[str]
        Eligibility criteria.
    schedule: str | None
        Schedule of events, as text.
    planned_n: int | dict[str, int] | None
        Planned sample size, in total or per arm.
    notes: str | None
    """

    arms: list[Arm] = field(default_factory=list)
    assignment: str | None = None
    inclusion: list[str] = field(default_factory=list)
    exclusion: list[str] = field(default_factory=list)
    schedule: str | None = None
    planned_n: int | dict[str, int] | None = None
    notes: str | None = None

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, self._normalize(name, value))

    @staticmethod
    def _normalize(name: str, value: Any) -> Any:
        if name == "arms":
            arms = [
                Arm.coerce(v)
                for v in ([] if value is None else [value] if isinstance(value, (str, dict, Arm)) else value)
            ]
            names = [a.name for a in arms]
            duplicates = sorted({n for n in names if names.count(n) > 1})
            if duplicates:
                raise ValueError(f"Duplicate arm name(s): {duplicates}.")
            return arms
        if name in ("inclusion", "exclusion"):
            return _str_list(value, name)
        if name == "planned_n" and value is not None:
            values = value.values() if isinstance(value, dict) else [value]
            if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in values):
                raise ValueError("`planned_n` must be a positive int, or a dict of positive ints per arm.")
        return value

    def update(self, **kwargs: Any) -> Protocol:
        """Sets several fields at once. Unknown names raise."""
        known = {f.name for f in fields(self)}
        unknown = sorted(set(kwargs) - known)
        if unknown:
            raise TypeError(f"Unknown Protocol field(s) {unknown}.")
        for name, value in kwargs.items():
            setattr(self, name, value)
        return self

    def to_dict(self) -> dict:
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["arms"] = [a.to_dict() for a in self.arms]
        out["inclusion"] = list(self.inclusion)
        out["exclusion"] = list(self.exclusion)
        if isinstance(self.planned_n, dict):
            out["planned_n"] = dict(self.planned_n)
        return out

    @classmethod
    def from_dict(cls, data: dict) -> Protocol:
        return cls(**data)
