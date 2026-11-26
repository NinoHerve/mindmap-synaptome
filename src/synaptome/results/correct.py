"""
Correcting several results as one family (DESIGN.md 8): e.g. one test per sensor type, three questions,
one family of p values.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .. import engine
from .pairwise import PairwiseResult

__all__ = ["correct"]


def correct(
    results: Sequence[PairwiseResult], method: str = "holm", alpha: float = 0.05
) -> list[PairwiseResult]:
    """
    Corrects the p values of several results as **one family**: every pair of every result is pooled, so
    `syn.correct([r_eeg, r_mag, r_grad], "holm")` controls the error rate over the three sensor types
    together. Each result keeps its question; the results given are left unchanged.

    Parameters
    ----------
    results: sequence of PairwiseResult
        Test results (`q.test(...)`), each counted once.

    method: str, optional
        `"holm"` (default), `"bonferroni"`, `"fdr_bh"`, `"fdr_by"` or `"none"`.

    alpha: float, optional
        Threshold of `significant` (default 0.05).

    Returns
    -------
    list[PairwiseResult]
        New results, in the order given. Each records the pooled family in `method["correction"]`
        (method, alpha, size and the titles of its members).
    """
    results = list(results)
    if not results:
        raise ValueError("correct() needs at least one result.")
    for r in results:
        if not isinstance(r, PairwiseResult):
            raise TypeError(
                f"correct() takes test results (q.test(...)), got {type(r).__name__}. Estimates have no p "
                "values to correct."
            )
    if len({id(r) for r in results}) != len(results):
        raise ValueError("A result is listed twice: each result counts once in the family.")
    p = np.concatenate([r._table["p"].to_numpy(dtype=float) for r in results])
    corrected, significant = engine.correct_pvalues(p, method, alpha)
    family = {
        "method": method,
        "alpha": alpha,
        "family": "results",
        "size": int(np.sum(~np.isnan(p))),
        "members": [r.title for r in results],
    }
    out, start = [], 0
    for r in results:
        stop = start + len(r._table)
        out.append(r._with_correction(corrected[start:stop], significant[start:stop], family))
        start = stop
    return out
