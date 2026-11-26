"""
Hypothesis tests applied to questions: a registry of tests (what each needs of a question's design, its
engine function, its default effect sizes) and the runner behind `q.test(...)` (DESIGN.md section 6).
"""

from .registry import TESTS, Test, get
from .run import ALTERNATIVES, compute_test

__all__ = ["ALTERNATIVES", "TESTS", "Test", "compute_test", "get"]
