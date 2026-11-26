"""
`EstimateResult`: how large, per group or per pair, with confidence intervals (DESIGN.md 7, 9).
"""

from __future__ import annotations

import datetime as dt
import time
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..estimates import compute_estimate
from ..estimates import get as get_estimator
from .base import Result, software_versions

if TYPE_CHECKING:
    from ..questions import Question

__all__ = ["EstimateResult", "run_estimate"]

_DIAGNOSTICS = ("bias", "se", "bias_se_ratio", "z0")


class EstimateResult(Result):
    """
    The answer of `q.estimate(...)`: one row per group (`by`, estimate, `ci_low`, `ci_high`, `n`) or per
    pair (`a`, `b`: the estimate is of `a - b`), and per `along` coordinate. Bootstrap intervals add the
    diagnostics `bias`, `se`, `bias_se_ratio`, `z0`; an ordered unit adds `n_eff`.
    """

    kind: ClassVar[str] = "estimate"

    @property
    def estimator(self) -> str:
        """The estimator's name (e.g. `"hodges_lehmann"`)."""
        return self._method["estimator"]

    def vs(self, reference: Any = None) -> pd.DataFrame:
        """
        One row per competitor of `reference`, oriented so that a **positive** value (above 0.5 for CLES,
        above 1 for an odds ratio) means the **reference is better**, using the question's
        `higher_is_better`.

        Parameters
        ----------
        reference: optional
            A level of the question's factor; default: the question's `reference`.

        Returns
        -------
        pd.DataFrame
            Columns `reference`, `competitor`, [`along`], `estimate`, `ci_low`, `ci_high` and the counts.
            Bootstrap diagnostics are left out (they don't transform like the estimate).
        """
        if self._method["family"] != "pair":
            what = "a per-group" if self._method["family"] == "group" else "an omnibus"
            raise ValueError(f"vs() compares pairs; {self.estimator} is {what} estimate.")
        reference = self._spec.get("reference") if reference is None else reference
        if reference is None:
            raise ValueError(
                "vs() needs a reference: call vs(reference=...), or ask the question with reference=."
            )
        flip = get_estimator(self.estimator).flip
        higher_is_better = self._spec.get("higher_is_better", True)
        rows = []
        for row in self._table.to_dict("records"):
            if reference not in (row["a"], row["b"]):
                continue
            swapped = row["b"] == reference
            turn = swapped != (not higher_is_better)  # reorient once, or not at all
            out = {"reference": reference, "competitor": row["a"] if swapped else row["b"]}
            out.update({k: v for k, v in row.items() if k not in ("a", "b", *_DIAGNOSTICS)})
            if turn:
                out["estimate"] = _flip(out["estimate"], flip)
                if "ci_low" in out:
                    out["ci_low"], out["ci_high"] = _flip(row["ci_high"], flip), _flip(row["ci_low"], flip)
            if swapped and "n_a" in out:
                out["n_a"], out["n_b"] = out["n_b"], out["n_a"]
            if "n_a" in out:
                out["n_reference"], out["n_competitor"] = out.pop("n_a"), out.pop("n_b")
            rows.append(out)
        if not rows:
            raise ValueError(f"No pair of this result involves {reference!r}.")
        return pd.DataFrame(rows)

    def _pretty(self, digits: int, vs: bool) -> pd.DataFrame:
        from .format import pretty_estimate

        return pretty_estimate(self, digits, vs)

    def _notes(self, vs: bool) -> list[str]:
        from .format import estimate_notes

        return estimate_notes(self, vs)


def _flip(value: float, how: str | None) -> float:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return value
    if how == "negate":
        return -value
    if how == "complement":
        return 1.0 - value
    if how == "reciprocal":
        if value == 0:
            return float("inf")
        return 0.0 if np.isinf(value) else 1.0 / value
    raise ValueError(f"This estimate can't be reoriented (flip={how!r}).")


def run_estimate(
    question: Question,
    name: str,
    ci: str | None = "analytic",
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int | None = 0,
    interval: str = "bca",
    replicates: str | bool | None = None,
    assume_independent: bool = False,
) -> EstimateResult:
    """Computes an estimate on `question` (see `Question.estimate`) and wraps it as an `EstimateResult`."""
    start = time.perf_counter()
    table, method = compute_estimate(
        question,
        name,
        ci=ci,
        confidence=confidence,
        n_boot=n_boot,
        seed=seed,
        interval=interval,
        replicates=replicates,
        assume_independent=assume_independent,
    )
    from .timing import timing

    return EstimateResult(
        question.to_dict(),
        method,
        table,
        question.data_key,
        dt.datetime.now(dt.timezone.utc),
        software_versions(),
        time.perf_counter() - start,
        question=question,
        timing=timing(question),
    )
