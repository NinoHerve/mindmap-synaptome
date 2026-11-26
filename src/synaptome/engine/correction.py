"""
Multiple-comparison correction.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats

__all__ = ["CORRECTION_METHODS", "correct_pvalues"]

CORRECTION_METHODS = ("none", "bonferroni", "holm", "fdr_bh", "fdr_by")


def correct_pvalues(
    p_values: ArrayLike, method: str = "fdr_bh", alpha: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """
    Adjusts one family of p-values for multiple comparisons.

    !!! note "Technical details"
        NaN p-values (e.g. from a test that couldn't run) are left out of the
        family: they stay NaN, are never significant, and don't count towards
        the family size.

    Parameters
    ----------
    p_values: array-like of shape (m,)

    method: str, optional
        - `"fdr_bh"` (default): Benjamini-Hochberg false discovery rate.
        - `"fdr_by"`: Benjamini-Yekutieli, FDR under arbitrary dependence.
        - `"holm"`: Holm-Bonferroni step-down, family-wise error rate.
        - `"bonferroni"`: `p * m`, family-wise error rate.
        - `"none"`: unchanged.

    alpha: float, optional
        Significance threshold applied to the corrected p-values (default 0.05).

    Returns
    -------
    p_corrected: np.ndarray of shape (m,)

    significant: np.ndarray[bool] of shape (m,)
        `p_corrected <= alpha`.
    """
    if method not in CORRECTION_METHODS:
        raise ValueError(f"Unknown correction method {method!r}. Choose from {list(CORRECTION_METHODS)}.")
    if not 0 < alpha < 1:
        raise ValueError(f"`alpha` must be in (0, 1), got {alpha}.")

    p = np.asarray(p_values, dtype=float).ravel()
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must be in [0, 1].")

    valid = ~np.isnan(p)
    p_corrected = np.full_like(p, np.nan)
    pv = p[valid]

    if pv.size == 0 or method == "none":
        p_corrected[valid] = pv
    elif method == "bonferroni":
        p_corrected[valid] = np.minimum(pv * pv.size, 1.0)
    elif method == "holm":
        order = np.argsort(pv)
        scaled = pv[order] * (pv.size - np.arange(pv.size))
        adjusted = np.minimum(np.maximum.accumulate(scaled), 1.0)
        out = np.empty_like(pv)
        out[order] = adjusted
        p_corrected[valid] = out
    else:
        p_corrected[valid] = stats.false_discovery_control(pv, method="bh" if method == "fdr_bh" else "by")

    significant = np.zeros(p.shape, dtype=bool)
    significant[valid] = p_corrected[valid] <= alpha
    return p_corrected, significant
