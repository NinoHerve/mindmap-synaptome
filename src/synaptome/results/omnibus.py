"""
`OmnibusResult`: one omnibus test across all the groups of a question ("do they differ at all?"), with
its effect size (DESIGN.md 6).
"""

from __future__ import annotations

from typing import ClassVar

import pandas as pd

from .tested import RowsResult

__all__ = ["OmnibusResult"]


class OmnibusResult(RowsResult):
    """
    The answer of `q.test("friedman" | "rm_anova" | "kruskal" | "anova")`: one row with `statistic`, `df`
    (or `df1`, `df2` for an F test), `p`, `p_corrected`, `significant`, `n` (paired: units observed in
    every group; independent: values), `k` (groups) and the effect sizes. Pairwise follow-ups are
    separate calls (`q.test("wilcoxon")`).
    """

    kind: ClassVar[str] = "omnibus"

    def _pretty(self, digits: int, vs: bool) -> pd.DataFrame:
        from .format import pretty_omnibus

        if vs:
            raise ValueError("vs() compares pairs; an omnibus test has none.")
        return pretty_omnibus(self, digits)

    def _notes(self, vs: bool) -> list[str]:
        from .format import omnibus_notes

        return omnibus_notes(self)
