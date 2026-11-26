"""
`Design`: the read-only description of what a question compares, read off the study (DESIGN.md 5.3).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Design"]

FACTOR_ROLES = ("dimension", "between", "crossed")


@dataclass(frozen=True, eq=False)
class Design:
    """
    What a question compares, once resolved on a study. Built by the question (`q.design`); read-only.

    Attributes
    ----------
    kind: str
        `"compare"`, `"compare_along"` or `"distribution"`.
    outcome: str
        The variable compared.
    by: str | None
        The factor compared across (None for a distribution without groups).
    factor_role: str | None
        Where `by` lives: `"dimension"` (a dimension of the outcome: a within-unit factor),
        `"between"` (a variable at the unit's level: a between-unit factor) or `"crossed"` (a variable at a
        level crossed with the unit: a within-unit factor).
    by_level: str | None
        The level of `by` when it is a variable.
    paired: bool | None
        True when `by` varies within the unit (paired / repeated measures), False when it is constant within
        it (independent samples); None for a distribution.
    groups: tuple
        The levels of `by` present after `subset`, in order.
    reference: Any
        The reference group, if any.
    pairs: tuple[tuple[Any, Any], ...]
        The pairs compared; `(a, b)` means `a - b`.
    higher_is_better: bool | None
    unit: str
        The unit of independence: a level, or a dimension of the outcome (`unit_is_dimension`).
    unit_is_dimension: bool
    ordered_unit: bool
        True when the observations are positions along an ordered dimension (serially correlated).
    n_units: int
        Units with at least one observed value.
    n_per_group: dict
        Units with an observed value, per group.
    n_per_pair: dict
        Units in the pair's complete cases: paired, units with both values; independent, units in either
        group. With `along`, only units observed at every coordinate.
    along: str | None
        The ordered dimension kept unreduced (`compare_along`).
    along_coordinates: tuple
    scale: str
        The scale of the analysed values: the outcome's, or the one its reductions give (a count or a
        proportion of booleans is ratio, a slope interval). `scale_assumed` is True when the outcome's
        scale wasn't declared (numbers are taken as interval).
    scale_assumed: bool
    binary: bool
        True when the analysed values are binary: a bool outcome (not reduced to proportions), or a
        category with two categories.
    replicates: tuple[str, ...]
        Replicate variables of the outcome (upstream bootstrap or jackknife draws).
    """

    kind: str
    outcome: str
    by: str | None
    factor_role: str | None
    by_level: str | None
    paired: bool | None
    groups: tuple
    reference: Any
    pairs: tuple
    higher_is_better: bool | None
    unit: str
    unit_is_dimension: bool
    ordered_unit: bool
    n_units: int
    n_per_group: Mapping = field(default_factory=dict)
    n_per_pair: Mapping = field(default_factory=dict)
    along: str | None = None
    along_coordinates: tuple = ()
    scale: str = "interval"
    scale_assumed: bool = False
    binary: bool = False
    replicates: tuple = ()

    @property
    def k(self) -> int:
        """Number of groups."""
        return len(self.groups)

    def factor_description(self) -> str | None:
        """`by` in statistical words, e.g. "a within-unit factor (dimension of 'score')"."""
        if self.by is None:
            return None
        if self.factor_role == "dimension" and self.unit_is_dimension:
            return f"a dimension of {self.outcome!r}, paired on the coordinates of {self.unit!r}"
        if self.factor_role == "dimension":
            return f"a within-{self.unit} factor (a dimension of {self.outcome!r})"
        if self.factor_role == "crossed":
            where = f"a variable at level {self.by_level!r}, crossed with {self.unit!r}"
            return f"a within-{self.unit} factor ({where})"
        return f"a between-{self.unit} factor (a variable at level {self.by_level!r})"

    def __repr__(self) -> str:
        how = "distribution" if self.paired is None else "paired" if self.paired else "independent"
        lines = [
            f"Design: {self.kind} {self.outcome!r}" + (f" by {self.by!r}" if self.by else "") + f" ({how})"
        ]
        if self.by is not None:
            levels = ", ".join(str(g) for g in self.groups)
            lines.append(f"  factor: {self.by!r}, {self.factor_description()}; {self.k} levels: {levels}")
        unit = f"positions along {self.unit!r} (serially correlated)" if self.unit_is_dimension else self.unit
        lines.append(f"  unit: {unit}, {self.n_units} observed")
        if self.along is not None:
            lines.append(f"  along: {self.along!r}, {len(self.along_coordinates)} coordinates")
        if self.pairs:
            shown = ", ".join(f"{a} - {b} (n={self.n_per_pair[(a, b)]})" for a, b in self.pairs)
            lines.append(f"  pairs: {shown}")
            if self.higher_is_better is False:
                lines.append("  lower is better")
        elif self.n_per_group:
            lines.append("  n: " + ", ".join(f"{g}={n}" for g, n in self.n_per_group.items()))
        scale = f"{self.scale} (assumed)" if self.scale_assumed else self.scale
        extra = ", binary" if self.binary else ""
        lines.append(f"  outcome: {self.outcome!r}, {scale} scale{extra}")
        if self.replicates:
            lines.append(f"  replicates: {', '.join(self.replicates)}")
        return "\n".join(lines)
