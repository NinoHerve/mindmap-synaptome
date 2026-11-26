"""
Questions: what is compared on which data. A question resolves its design and analysis table
from the study; tests, estimates and plots all read from it (DESIGN.md section 5).

Create questions from a study: `study.compare(...)`, `study.compare_along(...)`,
`study.distribution(...)`; rebuild a recorded one with `study.question(spec)`.
"""

from .base import STATUSES, Question, question_from_dict
from .compare import Compare
from .compare_along import CompareAlong
from .design import Design
from .distribution import Distribution
from .fingerprint import data_key

__all__ = [
    "STATUSES",
    "Compare",
    "CompareAlong",
    "Design",
    "Distribution",
    "Question",
    "data_key",
    "question_from_dict",
]
