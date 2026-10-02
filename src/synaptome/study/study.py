"""
The `Study` container.
"""

from __future__ import annotations

from typing import Any

from .info import StudyInfo
from .protocol import Protocol
from .units import UnitHierarchy
from .variables import VariableDictionary

__all__ = ["Study"]


class Study:
    """
    Everything about one study that does not depend on the questions asked of
    it: identity and context (`info`), the plan (`protocol`), the units and
    their hierarchy (`units`), the data dictionary (`variables`), and -- in
    later steps -- the values, attachments, and the analyses run on it.

    Parameters
    ----------
    title: str, optional
        The study's title.

    **info
        Any other `StudyInfo` field (`investigators`, `license`, `status`, ...).

    Examples
    --------
    >>> study = Study("Weight trial", license="CC-BY-4.0")
    >>> study.units.define("site > subject")
    >>> study.protocol.update(arms=["placebo", "treatment"], planned_n=120)
    """

    def __init__(self, title: str = "Untitled study", **info: Any) -> None:
        self.info = StudyInfo(title=title, **info)
        self.protocol = Protocol()
        self.units = UnitHierarchy()
        self.variables = VariableDictionary(self.units)
        self.units._name_check = self.variables.check_level_name

    @property
    def title(self) -> str:
        return self.info.title

    def __repr__(self) -> str:
        levels = (
            ", ".join(f"{lvl.name}({self.units.n_units(lvl.name)})" for lvl in self.units.levels) or "none"
        )
        status = f", {self.info.status}" if self.info.status else ""
        return f"Study({self.title!r}{status}; levels: {levels})"
