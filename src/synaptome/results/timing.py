"""
When a result's question was fixed relative to its data (DESIGN.md 9): "before data" when the question was
registered in the protocol before the first value of every variable it reads was added.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..questions import Question

__all__ = ["TIMINGS", "timing"]

TIMINGS = ("before data", "after data", "not pre-specified", "unknown")


def timing(question: Question) -> dict:
    """
    The timing of answers to `question`, from its study's protocol and value times.

    Returns
    -------
    dict
        - `timing`: `"before data"` (registered before the first value of every variable read),
          `"after data"`, `"not pre-specified"` (not in the protocol, or registered differently) or
          `"unknown"` (a variable has no first-added time, e.g. read from a file saved before it was
          recorded);
        - `status`, `registered_at`: of the registration (None when not pre-specified);
        - `first_data_at`: the earliest first-added time of the variables read;
        - `variables`: the variables the question reads.
    """
    study = question.study
    registration = study.protocol.match(question)
    variables = sorted({v.name for v in question._resolved_once().definitions})
    firsts = [study.first_added_at(v) for v in variables]
    known = [t for t in firsts if t is not None]
    first = min(known) if known else None
    if registration is None:
        label = "not pre-specified"
    elif len(known) < len(variables):
        label = "unknown"
    else:
        label = "before data" if registration.registered_at < first else "after data"
    return {
        "timing": label,
        "status": registration.status if registration else None,
        "registered_at": registration.registered_at.isoformat() if registration else None,
        "first_data_at": first.isoformat() if first else None,
        "variables": variables,
    }
