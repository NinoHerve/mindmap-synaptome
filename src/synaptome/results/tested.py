"""
Shared parts of test results (`q.test(...)`): the test's name and alpha, and the correction of results
whose rows each carry one p value (pairwise, omnibus, normality).
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from ..hypotheses.run import correction_columns
from .base import Result

__all__ = ["RowsResult", "TestResult"]


class TestResult(Result):
    """A result of `q.test(...)`."""

    __test__ = False  # not a pytest test class
    kind: ClassVar[str] = "test"

    @property
    def test(self) -> str:
        """The test's name."""
        return self._method["test"]

    @property
    def alpha(self) -> float:
        """The threshold of `significant`."""
        return self._method["correction"]["alpha"]


class RowsResult(TestResult):
    """A test result with one p value per row, corrected as one family."""

    kind: ClassVar[str] = "rows"

    def correct(self, method: str = "holm", alpha: float | None = None) -> RowsResult:
        """
        Corrects the p values of this result's rows as one family, giving a new result (this one is left
        unchanged). To correct several results together, use `synaptome.correct([...])`.

        Parameters
        ----------
        method: str, optional
            `"holm"` (default), `"bonferroni"`, `"fdr_bh"`, `"fdr_by"` or `"none"`.

        alpha: float, optional
            Threshold of `significant`; default: this result's.

        Returns
        -------
        A result of the same type.
        """
        alpha = self.alpha if alpha is None else alpha
        (corrected, significant), family = correction_columns(
            self._table["p"].to_numpy(dtype=float), method, alpha
        )
        family["family"] = self._method["correction"].get("family", "pairs")
        if family["family"] == "results":
            family["family"] = (
                "pairs" if "a" in self._table.columns else "tests" if self.kind == "omnibus" else "groups"
            )
        return self._with_correction(corrected, significant, family)

    def _with_correction(self, corrected: np.ndarray, significant: np.ndarray, family: dict) -> RowsResult:
        table = self._table.copy()
        table["p_corrected"] = corrected
        table["significant"] = significant
        return self._replace(table, {**self._method, "correction": family})
