"""
Estimates: how large, with no hypothesis. A registry of estimators (what each needs of a question's
design, its engine function and analytic interval) and the runner behind `q.estimate(...)`
(DESIGN.md section 7).
"""

from .registry import ESTIMATORS, FAMILIES, FLIPS, Estimator, get
from .run import CI_METHODS, compute_estimate

__all__ = ["CI_METHODS", "ESTIMATORS", "FAMILIES", "FLIPS", "Estimator", "compute_estimate", "get"]
