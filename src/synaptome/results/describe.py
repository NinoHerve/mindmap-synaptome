"""
`DescribeResult`: summary statistics of a question's outcome, per group (and per `along` coordinate),
read from the question's analysis table (DESIGN.md 5.2, 9).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pandas as pd

from .base import Result

if TYPE_CHECKING:
    from ..questions import Question

__all__ = ["DescribeResult", "run_describe"]

_INTERVAL = ("n", "missing", "mean", "sd", "median", "q1", "q3", "min", "max")
_ORDINAL = ("n", "missing", "median", "q1", "q3", "min", "max")
_BINARY = ("n", "missing", "proportion")


class DescribeResult(Result):
    """
    The answer of `q.describe()`: one row per group (`by`; one row without groups) and per `along`
    coordinate. Columns depend on the scale of the analysed values: interval or ratio: `n`, `missing`,
    `mean`, `sd`, `median`, `q1`, `q3`, `min`, `max`; ordinal: no `mean` / `sd` (their distances mean
    nothing); binary: `n`, `missing`, `proportion` (of True). `n` counts observed values, `missing` the
    NaN ones; `sd` uses `ddof=1`; quartiles are linear interpolations.
    """

    kind: ClassVar[str] = "describe"

    def _pretty(self, digits: int, vs: bool) -> pd.DataFrame:
        from .format import pretty_describe

        if vs:
            raise ValueError("vs() orients pairs on a reference; a description has no pairs.")
        return pretty_describe(self, digits)

    def _notes(self, vs: bool) -> list[str]:
        from .format import describe_notes

        return describe_notes(self)


def _summary(values: pd.Series, columns: tuple[str, ...]) -> dict:
    x = values.to_numpy(dtype=float)
    finite = x[~np.isnan(x)]
    out: dict = {"n": int(finite.size), "missing": int(x.size - finite.size)}
    empty = finite.size == 0
    stats = {
        "mean": lambda: finite.mean(),
        "sd": lambda: finite.std(ddof=1) if finite.size > 1 else np.nan,
        "median": lambda: np.median(finite),
        "q1": lambda: np.quantile(finite, 0.25),
        "q3": lambda: np.quantile(finite, 0.75),
        "min": lambda: finite.min(),
        "max": lambda: finite.max(),
        "proportion": lambda: finite.mean(),
    }
    for c in columns[2:]:
        out[c] = np.nan if empty else float(stats[c]())
    return out


def run_describe(question: Question) -> DescribeResult:
    """Summary statistics of `question`'s outcome (see `Question.describe`)."""
    from .run import wrap

    start = time.perf_counter()
    design = question.design
    data = question.data
    outcome = design.outcome
    if design.binary:
        columns = _BINARY
    elif design.scale in ("interval", "ratio"):
        columns = _INTERVAL
    elif design.scale == "ordinal":
        columns = _ORDINAL
    else:
        raise ValueError(
            f"describe() summarizes numbers, but the values of {outcome!r} are nominal with more than two "
            "categories. Count them with study.to_df(...).value_counts()."
        )
    if not (pd.api.types.is_numeric_dtype(data[outcome]) or pd.api.types.is_bool_dtype(data[outcome])):
        raise ValueError(
            f"describe() needs numeric values; {outcome!r} holds {data[outcome].dtype} values. Ordinal "
            "categories stored as labels are not supported yet: store them as integers (1, 2, 3, ...)."
        )
    groups = list(design.groups) if design.by is not None else [None]
    coords = list(design.along_coordinates) if design.along else [None]
    rows = []
    for g in groups:
        for c in coords:
            mask = np.ones(len(data), dtype=bool)
            if g is not None:
                mask &= (data[design.by] == g).to_numpy()
            if c is not None:
                mask &= (data[design.along] == c).to_numpy()
            row = {} if g is None else {design.by: g}
            if c is not None:
                row[design.along] = c
            row.update(_summary(data.loc[mask, outcome], columns))
            rows.append(row)
    method = {"describe": True, "scale": design.scale, "binary": design.binary}
    return wrap(DescribeResult, question, pd.DataFrame(rows), method, {}, start)
