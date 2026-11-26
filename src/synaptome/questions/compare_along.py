"""
`CompareAlong`: curves compared across the levels of a factor, coordinate by coordinate (DESIGN.md 5.2).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from .compare import Compare

if TYPE_CHECKING:
    from ..study import Study

__all__ = ["CompareAlong"]


class CompareAlong(Compare):
    """
    Curves compared across the levels of a factor along an ordered dimension kept unreduced:
    `study.compare_along(outcome, by=..., along=...)`. Answered by cluster permutation and by estimates per
    coordinate.

    Parameters
    ----------
    study, outcome, by, reference, pairs, higher_is_better, subset, reduce, unit, title, description,
    status, specified_at
        See `Compare` and `Question`.

    along: str
        An ordered dimension of the outcome (ordinal, interval or ratio scale).
    """

    kind: ClassVar[str] = "compare_along"
    _role_names: ClassVar[tuple[str, ...]] = ("by", "along", "reference", "pairs", "higher_is_better")

    def _check_roles(self, study: Study, outcome: str, **roles: Any) -> dict:
        out = super()._check_roles(study, outcome, **roles)
        along = out["along"]
        var = study.variables[outcome]
        if along is None:
            raise TypeError("CompareAlong needs `along`: the ordered dimension to compare along.")
        if along not in var.dim_names:
            raise ValueError(
                f"along={along!r} isn't a dimension of {outcome!r} (dimensions: {list(var.dim_names)})."
            )
        if along == out["by"]:
            raise ValueError(f"along={along!r} can't also be the question's `by`.")
        return out
