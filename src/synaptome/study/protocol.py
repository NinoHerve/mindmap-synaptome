"""
The protocol: what was planned before data collection, including the pre-specified questions and the log
of their amendments (DESIGN.md 4.1).
"""

from __future__ import annotations

import copy as _copy
import datetime as dt
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from ..questions import Question

__all__ = ["QUESTION_STATUSES", "Arm", "Protocol", "Registration"]

QUESTION_STATUSES = ("primary", "secondary", "exploratory")
# Fields of a question spec that describe it without changing the analysis.
_WORDING = ("specified_at", "description", "status")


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
        """The arm as JSON-safe data."""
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


@dataclass(frozen=True)
class Registration:
    """
    A pre-specified question, as registered in the protocol.

    Attributes
    ----------
    title: str
    spec: dict
        The question (`Question.to_dict`), with the registered `status`.
    status: str
        `"primary"`, `"secondary"` or `"exploratory"`.
    registered_at: datetime
        When `add_question` registered it (UTC), recorded by synaptome.
    """

    title: str
    spec: Mapping[str, Any]
    status: str
    registered_at: dt.datetime

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "status": self.status,
            "registered_at": self.registered_at.isoformat(),
            "spec": _copy.deepcopy(dict(self.spec)),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Registration:
        return cls(
            data["title"],
            dict(data["spec"]),
            data["status"],
            dt.datetime.fromisoformat(data["registered_at"]),
        )


def _comparable(spec: Mapping[str, Any]) -> dict:
    return {k: v for k, v in spec.items() if k not in _WORDING}


class _Questions(Mapping):
    """`protocol.questions`: registered questions by title, rebuilt on the study on each access."""

    def __init__(self, protocol: Protocol) -> None:
        self._protocol = protocol

    def __getitem__(self, title: str) -> Question:
        registrations = self._protocol._registrations
        if title not in registrations:
            raise KeyError(f"No question {title!r} in the protocol. Registered: {list(registrations)}.")
        study = self._protocol._study
        if study is None:
            raise ValueError(
                "This protocol isn't attached to a study, so its questions can't be rebuilt: assign it with "
                "study.protocol = protocol."
            )
        try:
            return study.question(registrations[title].spec)
        except KeyError as err:
            raise KeyError(
                f"Question {title!r} can't be rebuilt on this study: {err.args[0] if err.args else err}"
            ) from None

    def __iter__(self) -> Iterator[str]:
        return iter(self._protocol._registrations)

    def __len__(self) -> int:
        return len(self._protocol._registrations)

    def __repr__(self) -> str:
        return f"<protocol questions: {list(self)}>"


@dataclass
class Protocol:
    """
    What was planned, fixed before data collection. Descriptive: nothing here
    is used to address data, except the pre-specified questions
    (`add_question`), which results compare with the data's arrival
    (`result.timing`).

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
    questions: Mapping[str, Question]
        The registered questions by title, rebuilt on the study (read-only; see `add_question`).
    amendments: list[dict]
        Every removal or replacement of a registered question: `action`, `title`, `at`, `reason`, and the
        old `spec`, `status` and `registered_at`. A copy.
    """

    arms: list[Arm] = field(default_factory=list)
    assignment: str | None = None
    inclusion: list[str] = field(default_factory=list)
    exclusion: list[str] = field(default_factory=list)
    schedule: str | None = None
    planned_n: int | dict[str, int] | None = None
    notes: str | None = None
    _registrations: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _amendments: list = field(default_factory=list, init=False, repr=False, compare=False)
    _study: Any = field(default=None, init=False, repr=False, compare=False)

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        super().__setattr__(name, self._normalize(name, value))

    # -- pre-specified questions -------------------------------------------------------------------

    @property
    def questions(self) -> Mapping[str, Question]:
        """The registered questions by title, rebuilt on the study on each access (read-only)."""
        return _Questions(self)

    @property
    def amendments(self) -> list[dict]:
        """Every removal or replacement of a registered question, with its time and reason (a copy)."""
        return _copy.deepcopy(self._amendments)

    def add_question(
        self,
        question: Question,
        status: str | None = None,
        replace: bool = False,
        reason: str | None = None,
    ) -> Registration:
        """
        Registers a question as pre-specified, under its title. The time is recorded by synaptome (it can't
        be set): results compare it with when the first values they read were added (`result.timing`).
        The question can be written before any value exists.

        Parameters
        ----------
        question: Question
            From `study.compare(...)`, `compare_along` or `distribution`, with a unique `title`.

        status: str, optional
            `"primary"`, `"secondary"` or `"exploratory"`; default: the question's (when replacing, the
            registered one).

        replace: bool, optional
            Replace the question registered under this title (an amendment: logged, with a new
            registration time). Default False: a registered title raises.

        reason: str, optional
            Why it is replaced; required with `replace=True`.

        Returns
        -------
        Registration
        """
        # Check the type, not the instance: reading `design` would resolve the question on data that may
        # not exist yet.
        if not (hasattr(type(question), "to_dict") and hasattr(type(question), "design")):
            raise TypeError(
                f"add_question takes a question (study.compare(...)), got {type(question).__name__}."
            )
        title = question.title
        existing = self._registrations.get(title)
        if status is None:
            status = existing.status if replace and existing is not None else question.status
        if status not in QUESTION_STATUSES:
            raise ValueError(f"Unknown status {status!r}. Choose from {list(QUESTION_STATUSES)}.")
        if replace:
            if existing is None:
                raise ValueError(
                    f"No question {title!r} to replace. Registered: {list(self._registrations)}."
                )
            self._amend("replace", existing, reason)
        else:
            if reason is not None:
                raise ValueError(
                    "`reason` explains an amendment: pass it with replace=True or to remove_question."
                )
            if existing is not None:
                raise ValueError(
                    f"A question {title!r} is already registered (on {existing.registered_at:%Y-%m-%d %H:%M} "
                    "UTC). Give this one another title, or amend it with replace=True and a reason."
                )
        spec = {**question.to_dict(), "status": status}
        registration = Registration(title, spec, status, dt.datetime.now(dt.timezone.utc))
        self._registrations[title] = registration
        return registration

    def remove_question(self, title: str, reason: str) -> None:
        """Removes a registered question; the removal is logged in `amendments` with its reason."""
        if title not in self._registrations:
            raise KeyError(f"No question {title!r} in the protocol. Registered: {list(self._registrations)}.")
        self._amend("remove", self._registrations[title], reason)
        del self._registrations[title]

    def _amend(self, action: str, existing: Registration, reason: str | None) -> None:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(
                "Amending a registered question needs a `reason` (it is kept in protocol.amendments), e.g. "
                "reason='corrected the subset'."
            )
        self._amendments.append(
            {
                "action": action,
                "title": existing.title,
                "at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "reason": reason,
                "status": existing.status,
                "registered_at": existing.registered_at.isoformat(),
                "spec": _copy.deepcopy(dict(existing.spec)),
            }
        )

    def registration(self, title: str) -> Registration:
        """The registration of `title` (spec, status, time)."""
        if title not in self._registrations:
            raise KeyError(f"No question {title!r} in the protocol. Registered: {list(self._registrations)}.")
        return self._registrations[title]

    def registrations(self) -> pd.DataFrame:
        """One row per registered question: `title`, `kind`, `outcome`, `status`, `registered_at`."""
        rows = [
            {
                "title": r.title,
                "kind": r.spec.get("kind"),
                "outcome": r.spec.get("outcome"),
                "status": r.status,
                "registered_at": r.registered_at,
            }
            for r in self._registrations.values()
        ]
        return pd.DataFrame(rows, columns=["title", "kind", "outcome", "status", "registered_at"])

    def match(self, question: Question) -> Registration | None:
        """
        The registration this question is: same title and same analysis (roles, subset, reduce, unit; the
        wording fields `description`, `status`, `specified_at` are ignored), or None.
        """
        registration = self._registrations.get(question.title)
        if registration is None or _comparable(registration.spec) != _comparable(question.to_dict()):
            return None
        return registration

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
        known = {f.name for f in fields(self) if not f.name.startswith("_")}
        unknown = sorted(set(kwargs) - known)
        if unknown:
            raise TypeError(f"Unknown Protocol field(s) {unknown}.")
        for name, value in kwargs.items():
            setattr(self, name, value)
        return self

    def to_dict(self) -> dict:
        """The descriptive fields and the amendment log; registered questions are stored on their own."""
        out = {f.name: getattr(self, f.name) for f in fields(self) if not f.name.startswith("_")}
        out["arms"] = [a.to_dict() for a in self.arms]
        out["inclusion"] = list(self.inclusion)
        out["exclusion"] = list(self.exclusion)
        if isinstance(self.planned_n, dict):
            out["planned_n"] = dict(self.planned_n)
        out["amendments"] = self.amendments
        return out

    @classmethod
    def from_dict(cls, data: dict, registrations: list[Mapping] | None = None) -> Protocol:
        """From `to_dict` output, and the registrations (`Registration.to_dict`) stored beside it."""
        data = dict(data)
        amendments = data.pop("amendments", [])
        protocol = cls(**data)
        protocol._amendments = _copy.deepcopy(list(amendments))
        for entry in registrations or []:
            registration = Registration.from_dict(entry)
            protocol._registrations[registration.title] = registration
        return protocol
