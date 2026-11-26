"""
`Distribution`: how an outcome is distributed, overall or per group (DESIGN.md 5.2).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from .base import Question
from .compare import check_factor

if TYPE_CHECKING:
    from ..study import Study

__all__ = ["Distribution"]


class Distribution(Question):
    """
    How an outcome is distributed, overall or per level of a factor: `study.distribution(outcome, by=None)`.
    Answered by descriptive statistics and normality tests.

    Parameters
    ----------
    study, outcome, subset, reduce, unit, title, description, status, specified_at
        See `Question`.

    by: str, optional
        A factor (a dimension of the outcome or a categorical variable) to describe each level separately.
    """

    kind: ClassVar[str] = "distribution"
    _role_names: ClassVar[tuple[str, ...]] = ("by",)

    def _check_roles(self, study: Study, outcome: str, **roles: Any) -> dict:
        out = super()._check_roles(study, outcome, **roles)
        if out["by"] is not None:
            check_factor(study, outcome, out["by"])
        return out

    def _default_title(self) -> str:
        return "distribution of " + super()._default_title()
