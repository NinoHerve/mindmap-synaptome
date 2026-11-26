"""
Results: answers to questions, as plain values that carry their question, settings and data fingerprint
(DESIGN.md section 9). Never stored in the study; saved on their own as `.synr` files if wanted.
"""

from .base import RESULT_FORMAT, RESULT_FORMAT_VERSION, Result, load_result
from .cluster import ClusterResult
from .correct import correct
from .describe import DescribeResult
from .estimate import EstimateResult
from .normality import NormalityResult
from .omnibus import OmnibusResult
from .pairwise import PairwiseResult

__all__ = [
    "RESULT_FORMAT",
    "RESULT_FORMAT_VERSION",
    "ClusterResult",
    "DescribeResult",
    "EstimateResult",
    "NormalityResult",
    "OmnibusResult",
    "PairwiseResult",
    "Result",
    "correct",
    "load_result",
]
