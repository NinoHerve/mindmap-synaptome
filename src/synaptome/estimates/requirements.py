"""
Requirement checks shared by the estimate and test runners: scale wording, the design words used in
refusals, and the serial-correlation rule for an ordered unit (DESIGN.md 5.4, 6, 7).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .. import engine
from .registry import ESTIMATORS, Estimator

if TYPE_CHECKING:
    from ..questions import Design, Question

__all__ = [
    "check_assume_independent",
    "estimator_fits",
    "fitting_estimators",
    "scale_refusal",
    "scale_words",
    "serial_summary",
]

_WORDS = {
    ("interval", "ratio"): "an interval or ratio",
    ("ordinal", "interval", "ratio"): "an ordinal, interval or ratio",
}


def scale_words(scales: tuple[str, ...]) -> str:
    """`("interval", "ratio")` -> `"an interval or ratio"`."""
    return _WORDS.get(tuple(scales), " or ".join(scales))


def design_key(design: Design) -> str:
    """`"paired"` or `"independent"`."""
    return "paired" if design.paired else "independent"


def factor_words(design: Design) -> str:
    """`"within-subject factor (paired)"` / `"between-subject factor (independent)"`."""
    if design.paired:
        return f"within-{design.unit} factor (paired)"
    return f"between-{design.unit} factor (independent)"


def estimator_fits(est: Estimator, key: str, design: Design) -> bool:
    """Whether `est` suits the design: `key` is `"any"`, `"paired"` or `"independent"`."""
    return (
        (est.family == "group" or key in est.designs)
        and (est.family != "omnibus" or len(design.groups) >= est.min_groups)
        and design.scale in est.scales_for(key)
        and (est.binary is None or est.binary == design.binary)
    )


def fitting_estimators(family: str, key: str, design: Design) -> list[str]:
    """Names of the estimators of `family` that suit the design."""
    return [e.name for e in ESTIMATORS.values() if e.family == family and estimator_fits(e, key, design)]


def scale_refusal(name: str, scales: tuple[str, ...], design: Design, others: list[str], what: str) -> str:
    """The message refusing `name` on the design's scale; `what` names the alternatives (`"Tests"`)."""
    assumed = (
        f" (assumed: declare it with study.variables.update({design.outcome!r}, scale=...))"
        if design.scale_assumed
        else ""
    )
    fits = f"{what} that suit them: {others}." if others else f"No {what.lower()[:-1]} suits them yet."
    return (
        f"{name} needs {scale_words(scales)} scale, but the values of {design.outcome!r} are "
        f"{design.scale}{assumed}. {fits}"
    )


def serial_summary(question: Question) -> str:
    """
    The measured serial correlation of an ordered unit, for refusals: the smallest effective sample size
    over the question's pairs (paired: of the differences) or groups, e.g.
    `"effective sample size 23.4 of 300 positions"`.
    """
    design = question.design
    data = question.data
    series = []
    if design.kind != "distribution" and design.pairs and design.paired:
        for a, b in design.pairs:
            pair = question.pair_data(a, b)
            series.append(pair[a].to_numpy(dtype=float) - pair[b].to_numpy(dtype=float))
    elif design.by is not None:
        for g in design.groups:
            series.append(data.loc[data[design.by] == g, design.outcome].to_numpy(dtype=float))
    else:
        series.append(data[design.outcome].to_numpy(dtype=float))
    best = None
    for x in series:
        x = x[np.isfinite(x)]
        if x.size < 3:
            continue
        n_eff = engine.effective_sample_size(x)
        if best is None or n_eff < best[0]:
            best = (n_eff, x.size)
    if best is None:
        return "too few positions to measure it"
    return f"effective sample size {best[0]:.1f} of {best[1]} positions"


def check_assume_independent(design: Design, assume_independent: bool) -> None:
    """`assume_independent=True` only means something with an ordered unit."""
    if not isinstance(assume_independent, (bool, np.bool_)):
        raise TypeError(f"`assume_independent` must be True or False, got {assume_independent!r}.")
    if assume_independent and not design.ordered_unit:
        raise ValueError(
            f"assume_independent=True only applies when the unit is an ordered dimension (e.g. "
            f"unit='time'); here the unit is the level {design.unit!r}, whose units are independent by "
            "declaration. Remove it."
        )
