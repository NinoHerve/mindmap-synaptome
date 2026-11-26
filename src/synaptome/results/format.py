"""
Formatted tables of results (`result.to_frame(pretty=True)`, `result.to_markdown()`): numbers rounded,
p values in APA style, each estimate with its interval in one cell, the counts per row, and a note on
the method (DESIGN.md 9).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from .estimate import EstimateResult
    from .pairwise import PairwiseResult

__all__ = [
    "LABELS",
    "format_estimate",
    "format_number",
    "format_p",
    "markdown_table",
]

MISSING = "—"
MINUS = "\u2212"  # a true minus sign

LABELS = {
    "mean": "Mean",
    "median": "Median",
    "proportion": "Proportion",
    "mean_diff": "Mean difference",
    "hodges_lehmann": "HL shift",
    "prop_diff": "Difference in proportions",
    "odds_ratio": "Odds ratio",
    "cohens_d": "Cohen's d",
    "hedges_g": "Hedges' g",
    "cohens_dz": "Cohen's dz",
    "hedges_gz": "Hedges' gz",
    "rank_biserial": "Rank-biserial r",
    "cles": "CLES",
}
_STATISTICS = {
    "wilcoxon": "W",
    "paired_ttest": "t",
    "ttest_ess": "t",
    "ttest": "t",
    "welch": "t",
    "mannwhitneyu": "U",
    "mcnemar": "b",
}
_TEST_NAMES = {
    "wilcoxon": "Wilcoxon signed-rank test",
    "paired_ttest": "Paired t-test",
    "ttest_ess": "Paired t-test with the effective sample size",
    "ttest": "Student's t-test",
    "welch": "Welch's t-test",
    "mannwhitneyu": "Mann-Whitney U test",
    "mcnemar": "Exact McNemar test",
    "bootstrap": "Bootstrap test",
}
_CORRECTIONS = {
    "bonferroni": "Bonferroni",
    "holm": "Holm",
    "fdr_bh": "Benjamini-Hochberg (FDR)",
    "fdr_by": "Benjamini-Yekutieli (FDR)",
}
_INTERVALS = {"bca": "BCa", "percentile": "percentile", "basic": "basic"}
_SYMBOLS = {"two-sided": "≠", "greater": ">", "less": "<"}


def check_digits(digits: Any) -> None:
    if isinstance(digits, bool) or not isinstance(digits, int) or not 0 <= digits <= 10:
        raise ValueError(f"`digits` must be an integer from 0 to 10, got {digits!r}.")


def _missing(x: Any) -> bool:
    return x is None or (pd.api.types.is_scalar(x) and bool(pd.isna(x)))


def format_p(p: Any) -> str:
    """APA style: 3 decimals without the leading zero (`.032`), `< .001`, `> .999`; NaN -> `—`."""
    if _missing(p):
        return MISSING
    p = float(p)
    if p < 0.001:
        return "< .001"
    if p > 0.999:
        return "> .999"
    return f"{p:.3f}".lstrip("0")


def format_number(x: Any, digits: int = 2) -> str:
    """`x` to `digits` decimals with a true minus sign (U+2212); NaN -> `—`."""
    if _missing(x):
        return MISSING
    if isinstance(x, bool):
        return str(x)
    x = float(x)
    if math.isinf(x):
        return "∞" if x > 0 else f"{MINUS}∞"
    text = f"{x:.{digits}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return text.replace("-", MINUS)


def _whole(x: Any) -> str:
    if _missing(x):
        return MISSING
    x = float(x)
    return f"{x:.0f}" if x.is_integer() else f"{x:.1f}"


def format_estimate(estimate: Any, low: Any = None, high: Any = None, digits: int = 2) -> str:
    """`"0.42 [0.12, 0.71]"`, or `"0.42"` without an interval."""
    text = format_number(estimate, digits)
    if low is None and high is None:
        return text
    return f"{text} [{format_number(low, digits)}, {format_number(high, digits)}]"


def markdown_table(frame: pd.DataFrame) -> str:
    """A pipe table; columns whose cells all read as numbers are right-aligned."""
    cells = frame.astype(str).map(lambda c: c.replace("|", "\\|"))
    headers = [str(c).replace("|", "\\|") for c in frame.columns]

    def numeric(column: pd.Series) -> bool:
        values = [v for v in column if v != MISSING]
        return bool(values) and all(v[:1] in "0123456789.<>" + MINUS + "∞" for v in values)

    rules = ["---:" if numeric(cells[c]) else ":---" for c in cells.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(rules) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in cells.itertuples(index=False)]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Building blocks.
# ---------------------------------------------------------------------------


def _pair_columns(table: pd.DataFrame, vs: bool) -> dict:
    if vs:
        return {"Reference": table["reference"].astype(str), "Competitor": table["competitor"].astype(str)}
    return {"Pair": table["a"].astype(str) + f" {MINUS} " + table["b"].astype(str)}


def _counts(table: pd.DataFrame, vs: bool) -> pd.Series | None:
    if "n" in table.columns:
        return table["n"].map(_whole)
    first, second = ("n_reference", "n_competitor") if vs else ("n_a", "n_b")
    if first in table.columns:
        return table[first].map(_whole) + " / " + table[second].map(_whole)
    return None


def _estimate_cells(table: pd.DataFrame, value: str, low: str, high: str, digits: int) -> pd.Series:
    if low in table.columns:
        return pd.Series(
            [format_estimate(r[value], r[low], r[high], digits) for r in table.to_dict("records")],
            index=table.index,
        )
    return table[value].map(lambda x: format_number(x, digits))


def _confidence(method: Mapping) -> str:
    level = method.get("confidence")
    return f"{100 * level:g}% CI" if level else "CI"


def _correction_note(correction: Mapping | None) -> str | None:
    if not correction or correction.get("method") == "none":
        return None
    name = _CORRECTIONS.get(correction["method"], correction["method"])
    size = correction.get("size", 0)
    if correction.get("family") == "results":
        members = len(correction.get("members", []))
        return f"p values corrected with {name} across {size} comparisons of {members} results."
    if size <= 1:
        return None
    return f"p values corrected with {name} across {size} comparisons."


def _show_corrected(correction: Mapping | None) -> bool:
    return (
        bool(correction)
        and correction.get("method") != "none"
        and (correction.get("size", 0) > 1 or correction.get("family") == "results")
    )


def _independence_note(method: Mapping, spec: Mapping) -> str | None:
    if method.get("assume_independent"):
        return (
            f"Positions along {spec.get('unit')!r} treated as independent observations "
            "(assume_independent=True)."
        )
    return None


def _vs_note(spec: Mapping, vs: bool) -> str | None:
    if not vs:
        return None
    better = "higher" if spec.get("higher_is_better", True) else "lower"
    return (
        f"Oriented on the reference: positive differences mean the reference is better ({better} is better)."
    )


# ---------------------------------------------------------------------------
# Result tables.
# ---------------------------------------------------------------------------


def pretty_pairwise(result: PairwiseResult, digits: int, vs: bool) -> pd.DataFrame:
    method = result.method
    table = result.vs() if vs else result.table
    out = dict(_pair_columns(table, vs))
    test = method["test"]
    if vs and (method["alternative"] != "two-sided" or method.get("offset") not in (None, 0.0)):
        out["H1"] = [
            f"{_SYMBOLS[alt]} {format_number(off, digits)}"
            for alt, off in zip(table["alternative"], table["offset"], strict=True)
        ]
    if "statistic" in table.columns:
        statistic = _whole if test == "mcnemar" else (lambda x: format_number(x, digits))  # a count
        out[_STATISTICS.get(test, "Statistic")] = table["statistic"].map(statistic)
    if "df" in table.columns:
        out["df"] = table["df"].map(lambda x: format_number(x, 0 if float(x).is_integer() else digits))
    if "n_eff" in table.columns:
        out["n_eff"] = table["n_eff"].map(lambda x: format_number(x, 1))
    out["p"] = table["p"].map(format_p)
    correction = method.get("correction")
    if _show_corrected(correction):
        out[f"p ({correction['method']})"] = table["p_corrected"].map(format_p)
    counts = _counts(table, vs)
    if counts is not None:
        out["n"] = counts
    names = list(method.get("effect_sizes", {}))
    if test == "bootstrap":
        names = [method["estimator"], *names]
    for name in names:
        label = LABELS.get(name, name)
        has_ci = f"{name}_ci_low" in table.columns
        header = f"{label} [{_confidence(method)}]" if has_ci else label
        out[header] = _estimate_cells(table, name, f"{name}_ci_low", f"{name}_ci_high", digits)
    return pd.DataFrame(out)


def pairwise_notes(result: PairwiseResult, vs: bool) -> list[str]:
    method, spec = result.method, result.question_spec
    test = method["test"]
    name = _TEST_NAMES.get(test, test)
    if test == "bootstrap":
        name = f"Bootstrap test of {LABELS.get(method['estimator'], method['estimator'])}"
        if method.get("replicates"):
            detail = f"upstream draws from {method['replicates']!r}"
        else:
            detail = f"{method['n_boot']} draws, seed {method['seed']}"
        name += f" ({detail}, {_INTERVALS.get(method['interval'], method['interval'])} interval)"
    if test == "wilcoxon" and method.get("zero_method", "wilcox") != "wilcox":
        name += f" (zero differences: {method['zero_method']})"
    alternative, offset = method["alternative"], method.get("offset")
    null = {"odds_ratio": 1.0, "cles": 0.5}.get(method.get("estimator"), 0.0)
    notes = []
    if alternative == "two-sided" and offset in (None, null):
        notes.append(f"{name}, two-sided.")
    elif not vs:
        sided = "two-sided" if alternative == "two-sided" else "one-sided"
        quantity = (
            f"a {MINUS} b" if test != "bootstrap" else LABELS.get(method["estimator"], method["estimator"])
        )
        margin = f"{offset:g}".replace("-", MINUS)
        notes.append(f"{name}, {sided} (H1: {quantity} {_SYMBOLS[alternative]} {margin}).")
    else:
        notes.append(f"{name}; H1 per row, oriented on the reference.")
    for note in (
        _correction_note(method.get("correction")),
        _independence_note(method, spec),
        _vs_note(spec, vs),
    ):
        if note:
            notes.append(note)
    return notes


def pretty_estimate(result: EstimateResult, digits: int, vs: bool) -> pd.DataFrame:
    method, spec = result.method, result.question_spec
    table = result.vs() if vs else result.table
    out: dict[str, Any] = {}
    if method["family"] == "pair":
        out.update(_pair_columns(table, vs))
    elif spec.get("by") is not None:
        out[str(spec["by"])] = table[spec["by"]].astype(str)
    along = spec.get("along")
    if along is not None and along in table.columns:
        out[str(along)] = table[along].map(
            lambda x: format_number(x, digits) if isinstance(x, float) else str(x)
        )
    label = LABELS.get(method["estimator"], method["estimator"])
    header = f"{label} [{_confidence(method)}]" if "ci_low" in table.columns else label
    out[header] = _estimate_cells(table, "estimate", "ci_low", "ci_high", digits)
    counts = _counts(table, vs)
    if counts is not None:
        out["n"] = counts
    if "n_eff" in table.columns:
        out["n_eff"] = table["n_eff"].map(lambda x: format_number(x, 1))
    return pd.DataFrame(out)


def estimate_notes(result: EstimateResult, vs: bool) -> list[str]:
    method, spec = result.method, result.question_spec
    notes = []
    if method.get("ci") == "analytic":
        kind = "Analytic intervals"
        if spec.get("unit") and "n_eff" in result.table.columns:
            kind += " using the effective sample size"
        notes.append(f"{kind}.")
    elif method.get("ci") == "bootstrap":
        interval = _INTERVALS.get(method["interval"], method["interval"])
        if method.get("replicates"):
            notes.append(f"Bootstrap {interval} intervals from the upstream draws {method['replicates']!r}.")
        else:
            notes.append(f"Bootstrap {interval} intervals ({method['n_boot']} draws, seed {method['seed']}).")
    for note in (_independence_note(method, spec), _vs_note(spec, vs)):
        if note:
            notes.append(note)
    return notes
