"""
Results: answers to questions, as plain values that carry their question, settings and data fingerprint
(DESIGN.md section 9). Never stored in the study; saved on their own as `.synr` files if wanted.
"""

from .base import RESULT_FORMAT, RESULT_FORMAT_VERSION, Result, load_result
from .estimate import EstimateResult

__all__ = ["RESULT_FORMAT", "RESULT_FORMAT_VERSION", "EstimateResult", "Result", "load_result"]
