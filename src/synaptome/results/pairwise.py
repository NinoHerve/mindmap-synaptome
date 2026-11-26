"""
`PairwiseResult`: a two-group test run once per pair of a question, with its effect sizes and the
corrected p values (DESIGN.md 6, 8, 9).
"""

from __future__ import annotations

import datetime as dt
import time
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..estimates import get as get_estimator
from ..hypotheses import compute_test
from ..hypotheses.run import correction_columns
from .base import Result, software_versions
from .estimate import _flip

if TYPE_CHECKING:
    from ..questions import Question

__all__ = ["PairwiseResult", "run_test"]

_DROPPED = ("statistic", "bias", "se", "bias_se_ratio", "z0")
_OPPOSITE = {"greater": "less", "less": "greater", "two-sided": "two-sided"}


class PairwiseResult(Result):
    """
    The answer of `q.test(...)`: one row per pair (`a`, `b`: the test is of `a - b` against `offset`), with
    `statistic` (and `df`, `n_eff` where they apply), `p`, `p_corrected`, `significant`, the counts
    (`n` paired, `n_a` / `n_b` independent), and per effect size its estimate (column named after it) and
    interval (`<name>_ci_low`, `<name>_ci_high`). The bootstrap test adds its estimator, its interval and
    the bias diagnostics.
    """

    kind: ClassVar[str] = "pairwise"

    @property
    def test(self) -> str:
        return self._method["test"]

    @property
    def alpha(self) -> float:
        return self._method["correction"]["alpha"]

    # -- correction ---------------------------------------------------------------------------

    def correct(self, method: str = "holm", alpha: float | None = None) -> PairwiseResult:
        """
        Corrects the p values of this result's pairs as one family, giving a new result (this one is left
        unchanged). To correct several results together, use `synaptome.correct([...])`.

        Parameters
        ----------
        method: str, optional
            `"holm"` (default), `"bonferroni"`, `"fdr_bh"`, `"fdr_by"` or `"none"`.

        alpha: float, optional
            Threshold of `significant`; default: this result's.

        Returns
        -------
        PairwiseResult
        """
        alpha = self.alpha if alpha is None else alpha
        (corrected, significant), family = correction_columns(
            self._table["p"].to_numpy(dtype=float), method, alpha
        )
        return self._with_correction(corrected, significant, family)

    def _with_correction(
        self, corrected: np.ndarray, significant: np.ndarray, family: dict
    ) -> PairwiseResult:
        table = self._table.copy()
        table["p_corrected"] = corrected
        table["significant"] = significant
        return self._replace(table, {**self._method, "correction": family})

    # -- views --------------------------------------------------------------------------------

    def _effect_names(self) -> list[str]:
        names = list(self._method.get("effect_sizes", {}))
        if self.test == "bootstrap":
            names.insert(0, self._method["estimator"])
        return names

    def vs(self, reference: Any = None) -> pd.DataFrame:
        """
        One row per competitor of `reference`, oriented so that a **positive** effect (above 0.5 for CLES,
        above 1 for an odds ratio) means the **reference is better**, using the question's
        `higher_is_better`. The hypothesis is reoriented to match: `alternative` (greater <-> less) and
        `offset` are flipped with the effect, so p values are unchanged.

        Parameters
        ----------
        reference: optional
            A level of the question's factor; default: the question's `reference`.

        Returns
        -------
        pd.DataFrame
            Columns `reference`, `competitor`, `alternative`, `offset`, the p values, the counts and the
            effect sizes. The test statistic and the bootstrap diagnostics are left out (they don't
            transform like the effect).
        """
        reference = self._spec.get("reference") if reference is None else reference
        if reference is None:
            raise ValueError(
                "vs() needs a reference: call vs(reference=...), or ask the question with reference=."
            )
        higher_is_better = self._spec.get("higher_is_better", True)
        flips = {name: get_estimator(name).flip for name in self._effect_names()}
        quantity = flips[self._method["estimator"]] if self.test == "bootstrap" else "negate"
        alternative, offset = self._method["alternative"], self._method.get("offset", 0.0)
        rows = []
        for row in self._table.to_dict("records"):
            if reference not in (row["a"], row["b"]):
                continue
            swapped = row["b"] == reference
            turn = swapped != (not higher_is_better)
            out: dict[str, Any] = {
                "reference": reference,
                "competitor": row["a"] if swapped else row["b"],
                "alternative": _OPPOSITE[alternative] if turn else alternative,
                "offset": _flip(offset, quantity) if turn else offset,
            }
            out.update({k: v for k, v in row.items() if k not in ("a", "b", *_DROPPED)})
            if turn:
                for name, flip in flips.items():
                    out[name] = _flip(row[name], flip)
                    if f"{name}_ci_low" in row:
                        out[f"{name}_ci_low"] = _flip(row[f"{name}_ci_high"], flip)
                        out[f"{name}_ci_high"] = _flip(row[f"{name}_ci_low"], flip)
            if "n_a" in out:
                first, second = (
                    (out.pop("n_b"), out.pop("n_a")) if swapped else (out.pop("n_a"), out.pop("n_b"))
                )
                out["n_reference"], out["n_competitor"] = first, second
            rows.append(out)
        if not rows:
            raise ValueError(f"No pair of this result involves {reference!r}.")
        return pd.DataFrame(rows)

    def _pair(self, a: Any, b: Any) -> tuple[Any, Any]:
        pairs = list(zip(self._table["a"], self._table["b"], strict=True))
        if a is None and b is None:
            if len(pairs) != 1:
                raise ValueError(
                    f"This result has {len(pairs)} pairs: name one, e.g. ({pairs[0][0]!r}, {pairs[0][1]!r})."
                )
            return pairs[0]
        if (a, b) in pairs:
            return a, b
        if (b, a) in pairs:
            raise ValueError(f"The pair is ({b!r}, {a!r}) in this result (a - b): ask for it in that order.")
        raise ValueError(f"({a!r}, {b!r}) isn't a pair of this result. Pairs: {pairs}.")

    def differences(self, a: Any = None, b: Any = None) -> pd.DataFrame:
        """
        Paired tests: the per-unit differences behind the test of the pair `a - b` (default: the only
        pair), read from the question's data.

        Returns
        -------
        pd.DataFrame
            The unit columns, `a`, `b` (values) and `difference` (`a - b`, before any `offset`).
        """
        if self._method["design"] != "paired":
            raise ValueError(
                "differences() is for paired tests: independent samples have no unit-wise differences."
            )
        a, b = self._pair(a, b)
        pair = self.question.pair_data(a, b)
        pair["difference"] = pair[a].astype(float) - pair[b].astype(float)
        return pair

    def draws(self, a: Any = None, b: Any = None) -> pd.DataFrame:
        """
        Bootstrap test: the draws of its estimator behind the p value and the interval, for the pair
        `a - b` (default: every pair).

        Returns
        -------
        pd.DataFrame
            Columns `a`, `b`, `draw`, `value`.
        """
        if "draws" not in self._extras:
            raise ValueError(f"draws() is for the bootstrap test; {self.test} has no draws.")
        draws = self._extras["draws"]
        if a is None and b is None:
            return draws.copy()
        a, b = self._pair(a, b)
        return draws[(draws["a"] == a) & (draws["b"] == b)].reset_index(drop=True)

    # -- formatted tables ---------------------------------------------------------------------

    def _pretty(self, digits: int, vs: bool) -> pd.DataFrame:
        from .format import pretty_pairwise

        return pretty_pairwise(self, digits, vs)

    def _notes(self, vs: bool) -> list[str]:
        from .format import pairwise_notes

        return pairwise_notes(self, vs)


def run_test(question: Question, name: str, **kwargs: Any) -> PairwiseResult:
    """Runs a test on `question` (see `Question.test`) and wraps it as a `PairwiseResult`."""
    start = time.perf_counter()
    table, method, extras = compute_test(question, name, **kwargs)
    return PairwiseResult(
        question.to_dict(),
        method,
        table,
        question.data_key,
        dt.datetime.now(dt.timezone.utc),
        software_versions(),
        time.perf_counter() - start,
        question=question,
        extras=extras,
    )
