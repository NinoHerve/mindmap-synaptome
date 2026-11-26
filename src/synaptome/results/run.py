"""
Running tests and summaries on a question: wraps the plain tables of `hypotheses.compute_test` and
`results.describe` in their result types. `Question.test` / `Question.describe` call these.
"""

from __future__ import annotations

import datetime as dt
import time
from typing import TYPE_CHECKING, Any

from ..hypotheses import compute_test
from ..hypotheses import get as get_test
from .base import Result, software_versions
from .cluster import ClusterResult
from .normality import NormalityResult
from .omnibus import OmnibusResult
from .pairwise import PairwiseResult
from .timing import timing

if TYPE_CHECKING:
    from ..questions import Question

__all__ = ["run_test", "wrap"]

_RESULTS: dict[str, type[Result]] = {
    "pairwise": PairwiseResult,
    "omnibus": OmnibusResult,
    "cluster": ClusterResult,
    "normality": NormalityResult,
}


def wrap(cls: type[Result], question: Question, table, method, extras, start: float) -> Result:
    """A result of type `cls` for `question`, stamped now."""
    return cls(
        question.to_dict(),
        method,
        table,
        question.data_key,
        dt.datetime.now(dt.timezone.utc),
        software_versions(),
        time.perf_counter() - start,
        question=question,
        extras=extras,
        timing=timing(question),
    )


def run_test(question: Question, name: str, **kwargs: Any) -> Result:
    """Runs a test on `question` (see `Question.test`) and wraps it in the result type of the test."""
    start = time.perf_counter()
    table, method, extras = compute_test(question, name, **kwargs)
    return wrap(_RESULTS[get_test(name).result], question, table, method, extras, start)
