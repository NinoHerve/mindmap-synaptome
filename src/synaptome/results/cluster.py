"""
`ClusterResult`: the clusters of a cluster permutation test along a dimension, per pair, with the two
correction families (DESIGN.md 6, 8).
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pandas as pd

from ..hypotheses.run import cluster_correction
from .tested import TestResult

__all__ = ["ClusterResult"]

_OPPOSITE = {"greater": "less", "less": "greater", "two-sided": "two-sided"}


class ClusterResult(TestResult):
    """
    The answer of `compare_along(...).test("cluster_permutation")`: one row per cluster of each pair
    (`a`, `b`: curves of `a - b`), with the coordinates it spans (`start`, `stop`, both included,
    `n_coordinates`), its `mass` (sum of t, signed: positive where `a` is higher), `p`, `p_corrected`,
    `significant` and the counts. A pair without any cluster has no row: `verdict()` lists every pair.

    Extra tables: `curve()` (t at each coordinate), `null()` (largest cluster mass of each permutation),
    and the pairs tested (`verdict()`).
    """

    kind: ClassVar[str] = "cluster"

    @property
    def family(self) -> str:
        """The correction family: `"cluster"` or `"pair"`."""
        return self._method["correction"]["family"]

    def correct(
        self, method: str = "holm", alpha: float | None = None, family: str = "cluster"
    ) -> ClusterResult:
        """
        Corrects the cluster p values for testing several pairs, giving a new result.

        !!! note "Technical details"
            The permutation test already controls the family-wise error along the axis within a pair. Two
            families for the pairs: `"cluster"` (default) pools every cluster of every pair; `"pair"`
            corrects one p per pair (its smallest cluster p, 1 without a cluster) across every pair
            tested, and each cluster's corrected p is the larger of its pair's corrected p and its own.

        Parameters
        ----------
        method: str, optional
            `"holm"` (default), `"bonferroni"`, `"fdr_bh"`, `"fdr_by"` or `"none"`.

        alpha: float, optional
            Default: this result's.

        family: str, optional
            `"cluster"` (default) or `"pair"`.

        Returns
        -------
        ClusterResult
        """
        alpha = self.alpha if alpha is None else alpha
        (corrected, significant), record = cluster_correction(
            self._table, self._extras["pairs"], method, alpha, family
        )
        table = self._table.copy()
        table["p_corrected"] = corrected
        table["significant"] = significant
        return self._replace(table, {**self._method, "correction": record})

    def verdict(self) -> pd.DataFrame:
        """
        One row per pair tested: `a`, `b`, `n_clusters`, `p_min` (smallest cluster p, 1 without a
        cluster), `p_corrected` (smallest corrected p of its clusters; with `family="pair"` and no cluster,
        1), `significant` (any significant cluster) and `where` (the significant clusters' spans).
        """
        rows = []
        for pair in self._extras["pairs"].to_dict("records"):
            a, b = pair["a"], pair["b"]
            clusters = self._table[(self._table["a"] == a) & (self._table["b"] == b)]
            sig = clusters[clusters["significant"]]
            empty = clusters.empty
            rows.append(
                {
                    "a": a,
                    "b": b,
                    "n_clusters": len(clusters),
                    "p_min": 1.0 if empty else float(clusters["p"].min()),
                    "p_corrected": (1.0 if self.family == "pair" else np.nan)
                    if empty
                    else float(clusters["p_corrected"].min()),
                    "significant": bool(len(sig)),
                    "where": [(r["start"], r["stop"]) for r in sig.to_dict("records")],
                }
            )
        return pd.DataFrame(rows)

    def curve(self, a: Any = None, b: Any = None) -> pd.DataFrame:
        """The t statistic at each coordinate, for the pair `a - b` (default: every pair)."""
        return self._extra_rows("curve", a, b)

    def null(self, a: Any = None, b: Any = None) -> pd.DataFrame:
        """The largest cluster mass of each permutation (0 without a cluster), per pair."""
        return self._extra_rows("null", a, b)

    def _extra_rows(self, name: str, a: Any, b: Any) -> pd.DataFrame:
        frame = self._extras[name]
        if a is None and b is None:
            return frame.copy()
        pairs = list(zip(self._extras["pairs"]["a"], self._extras["pairs"]["b"], strict=True))
        if (a, b) not in pairs:
            raise ValueError(f"({a!r}, {b!r}) isn't a pair of this result (a - b). Pairs: {pairs}.")
        return frame[(frame["a"] == a) & (frame["b"] == b)].reset_index(drop=True)

    def vs(self, reference: Any = None) -> pd.DataFrame:
        """
        The clusters of the pairs with `reference`, oriented so that a **positive** mass means the
        **reference is better** (using the question's `higher_is_better`); `alternative` turns with it.

        Returns
        -------
        pd.DataFrame
            Columns `reference`, `competitor`, `alternative`, then the cluster columns.
        """
        reference = self._spec.get("reference") if reference is None else reference
        if reference is None:
            raise ValueError(
                "vs() needs a reference: call vs(reference=...), or ask the question with reference=."
            )
        pairs = list(zip(self._extras["pairs"]["a"], self._extras["pairs"]["b"], strict=True))
        if not any(reference in p for p in pairs):
            raise ValueError(f"No pair of this result involves {reference!r}.")
        higher_is_better = self._spec.get("higher_is_better", True)
        alternative = self._method["alternative"]
        rows = []
        for row in self._table.to_dict("records"):
            if reference not in (row["a"], row["b"]):
                continue
            swapped = row["b"] == reference
            turn = swapped != (not higher_is_better)
            out = {
                "reference": reference,
                "competitor": row["a"] if swapped else row["b"],
                "alternative": _OPPOSITE[alternative] if turn else alternative,
            }
            out.update({k: v for k, v in row.items() if k not in ("a", "b")})
            if turn:
                out["mass"] = -row["mass"]
            if "n_a" in out:
                first, second = (
                    (out.pop("n_b"), out.pop("n_a")) if swapped else (out.pop("n_a"), out.pop("n_b"))
                )
                out["n_reference"], out["n_competitor"] = first, second
            rows.append(out)
        columns = None if rows else ["reference", "competitor", "alternative", *self._table.columns[2:]]
        return pd.DataFrame(rows, columns=columns)

    def _pretty(self, digits: int, vs: bool) -> pd.DataFrame:
        from .format import pretty_cluster

        return pretty_cluster(self, digits, vs)

    def _notes(self, vs: bool) -> list[str]:
        from .format import cluster_notes

        return cluster_notes(self, vs)
