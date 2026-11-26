"""
`Compare`: an outcome compared across the levels of a factor (DESIGN.md 5.2).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from .base import Question

if TYPE_CHECKING:
    from ..study import Study

__all__ = ["Compare"]


def check_factor(study: Study, outcome: str, by: Any) -> None:
    """`by` must name a dimension of the outcome or a variable (the rest is checked on resolution)."""
    var = study.variables[outcome]
    if not isinstance(by, str):
        raise TypeError(f"`by` must be the name of a dimension or a variable, got {by!r}.")
    if by not in var.dim_names and by not in study.variables:
        raise ValueError(
            f"by={by!r} is neither a dimension of {outcome!r} ({list(var.dim_names)}) nor a variable of "
            "the study."
        )


def check_pairs(reference: Any, pairs: Any) -> list | None:
    if reference is not None and pairs is not None:
        raise ValueError("Give `reference` or `pairs`, not both.")
    if pairs is None:
        return None
    out = []
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"Each pair is two levels (a, b), compared as a - b; got {pair!r}.")
        if pair[0] == pair[1]:
            raise ValueError(f"A pair needs two different levels, got {tuple(pair)!r}.")
        out.append(tuple(pair))
    if not out:
        raise ValueError("`pairs` is empty.")
    if len(set(out)) != len(out):
        raise ValueError(f"`pairs` lists the same pair twice: {out}.")
    return out


class Compare(Question):
    """
    An outcome compared across the levels of a factor: `study.compare(outcome, by=...)`.

    Whether the comparison is paired or independent is read from where `by` lives: a dimension of the
    outcome, or a variable at a level crossed with the unit, varies within each unit (paired); a variable
    at the unit's level is constant within it (independent).

    Parameters
    ----------
    study, outcome, subset, reduce, unit, title, description, status, specified_at
        See `Question`.

    by: str
        The factor: a dimension of the outcome or a categorical variable.

    reference: optional
        A level of `by` that every other level is compared with; pairs are then `(reference, other)`.

    pairs: list of (a, b), optional
        The pairs to compare, each as `a - b`. Default: every pair. Give `reference` or `pairs`, not both.

    higher_is_better: bool, optional
        Orients answers (results say "positive = reference better"). Default True.
    """

    kind: ClassVar[str] = "compare"
    _role_names: ClassVar[tuple[str, ...]] = ("by", "reference", "pairs", "higher_is_better")

    def _check_roles(self, study: Study, outcome: str, **roles: Any) -> dict:
        out = super()._check_roles(study, outcome, **roles)
        if out["by"] is None:
            raise TypeError(f"{type(self).__name__} needs `by`: the factor to compare across.")
        check_factor(study, outcome, out["by"])
        out["pairs"] = check_pairs(out["reference"], out["pairs"])
        if out["higher_is_better"] is None:
            out["higher_is_better"] = True
        if not isinstance(out["higher_is_better"], bool):
            raise TypeError("`higher_is_better` must be True or False.")
        return out
