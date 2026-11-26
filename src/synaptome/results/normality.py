"""
`NormalityResult`: a normality test per group, or per pair of a paired comparison on its differences
(DESIGN.md 6).
"""

from __future__ import annotations

from typing import ClassVar

import pandas as pd

from .tested import RowsResult

__all__ = ["NormalityResult"]


class NormalityResult(RowsResult):
    """
    The answer of `q.test("shapiro" | "normaltest")`: one row per group (`by`; a single row without
    groups) or, for a paired comparison, per pair (`a`, `b`: the differences `a - b`, what a paired t-test
    assumes normal), with `statistic`, `p`, `p_corrected`, `significant` and `n`. The null hypothesis is
    normality: a small p is evidence *against* it. Not corrected by default (a diagnostic, not a claim).
    """

    kind: ClassVar[str] = "normality"

    def _pretty(self, digits: int, vs: bool) -> pd.DataFrame:
        from .format import pretty_normality

        if vs:
            raise ValueError("vs() orients pairs on a reference; a normality test has no direction.")
        return pretty_normality(self, digits)

    def _notes(self, vs: bool) -> list[str]:
        from .format import normality_notes

        return normality_notes(self)
