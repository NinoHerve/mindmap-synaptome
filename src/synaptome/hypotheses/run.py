"""
Running a test on a question (`q.test(...)`): checks the test against the question's design, runs it
once per pair on that pair's complete cases, adds effect sizes through `synaptome.estimates` (so they
equal `q.estimate`), and applies the correction. Returns plain data; `results.pairwise` wraps it in a
`PairwiseResult`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .. import engine
from ..estimates import compute_estimate
from ..estimates import get as get_estimator
from ..estimates.requirements import (
    check_assume_independent,
    design_key,
    estimator_fits,
    factor_words,
    fitting_estimators,
    scale_refusal,
    serial_summary,
)
from .registry import TESTS, Test, get

if TYPE_CHECKING:
    from ..questions import Design, Question

__all__ = ["ALTERNATIVES", "compute_test", "correction_columns"]

ALTERNATIVES = ("two-sided", "greater", "less")
_NULLS = {"negate": 0.0, "complement": 0.5, "reciprocal": 1.0}
_DIAGNOSTICS = ("bias", "se", "bias_se_ratio", "z0")


def compute_test(
    question: Question,
    name: str,
    alternative: str = "two-sided",
    offset: float | None = None,
    effect_sizes: str | tuple[str, ...] | list[str] | None = None,
    correction: str = "holm",
    alpha: float = 0.05,
    assume_independent: bool = False,
    **params: Any,
) -> tuple[pd.DataFrame, dict, dict[str, pd.DataFrame]]:
    """
    Runs test `name` on `question`, once per pair. See `Question.test` for the parameters.

    Returns
    -------
    (table, method, extras): tuple
        One row per pair (`a - b`): statistic, p, corrected p, verdict, counts and effect sizes;
        `method` records the test and every setting used; `extras` holds further tables (`draws` for
        the bootstrap test).

    Raises
    ------
    ValueError
        When the test doesn't suit the question (kind, design, scale, binary outcome, ordered unit) or a
        setting is invalid, naming what to use instead.
    """
    test = get(name)
    params = _check_params(test, params)
    _check_settings(alternative, correction, alpha)
    if question.kind not in test.answers:
        raise ValueError(_kind_refusal(test, question.kind))
    design = question.design
    check_assume_independent(design, assume_independent)
    key = _check_requirements(test, question, design, params, assume_independent)
    offset = _check_offset(test, params, offset)
    _check_numeric(name, question.data, design.outcome)
    sizes = _effect_sizes(test, key, design, effect_sizes, assume_independent)

    extras: dict[str, pd.DataFrame] = {}
    if test.function is None:
        table, boot_method, draws = _bootstrap(
            question, design, params, offset, alternative, alpha, assume_independent
        )
        extras["draws"] = draws
    else:
        table = _engine_rows(question, design, test, alternative, offset, params)
        boot_method = {}
    confidence = 1 - alpha
    effect_methods = {}
    for size, ci in sizes.items():
        frame, _ = compute_estimate(
            question, size, ci=ci, confidence=confidence, assume_independent=assume_independent
        )
        if frame[["a", "b"]].values.tolist() != table[["a", "b"]].values.tolist():  # pragma: no cover
            raise RuntimeError("Effect-size rows don't line up with the test's pairs.")
        table[size] = frame["estimate"].to_numpy()
        if ci is not None:
            table[f"{size}_ci_low"] = frame["ci_low"].to_numpy()
            table[f"{size}_ci_high"] = frame["ci_high"].to_numpy()
        effect_methods[size] = ci

    corrected, family = correction_columns(table["p"].to_numpy(dtype=float), correction, alpha)
    position = list(table.columns).index("p") + 1
    table.insert(position, "p_corrected", corrected[0])
    table.insert(position + 1, "significant", corrected[1])

    method: dict[str, Any] = {"test": name, "design": key, "alternative": alternative}
    if test.offset or test.function is None:
        method["offset"] = offset
    method.update({k: v for k, v in params.items() if k not in boot_method and k != "replicates"})
    method.update(boot_method)
    method["effect_sizes"] = effect_methods
    method["confidence"] = confidence
    method["correction"] = family
    if assume_independent:
        method["assume_independent"] = True
    return table, method, extras


def correction_columns(
    p: np.ndarray, method: str, alpha: float
) -> tuple[tuple[np.ndarray, np.ndarray], dict]:
    """Corrected p values and verdicts of one family, and its record for `result.method`."""
    corrected, significant = engine.correct_pvalues(p, method, alpha)
    family = {"method": method, "alpha": alpha, "family": "pairs", "size": int(np.sum(~np.isnan(p)))}
    return (corrected, significant), family


# ---------------------------------------------------------------------------
# Checks.
# ---------------------------------------------------------------------------


def _check_params(test: Test, params: dict) -> dict:
    unknown = sorted(set(params) - set(test.params))
    if unknown:
        accepted = ["alternative", *(["offset"] if test.offset else []), *test.params]
        raise TypeError(f"{test.name} takes no parameter {unknown}. Its parameters: {accepted}.")
    return {**test.params, **params}


def _check_settings(alternative, correction, alpha) -> None:
    if alternative not in ALTERNATIVES:
        raise ValueError(f"Unknown alternative {alternative!r}. Choose from {list(ALTERNATIVES)}.")
    if correction not in engine.CORRECTION_METHODS:
        raise ValueError(f"Unknown correction {correction!r}. Choose from {list(engine.CORRECTION_METHODS)}.")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        raise ValueError(f"`alpha` must be a number between 0 and 1 (e.g. 0.05), got {alpha!r}.")


def _kind_refusal(test: Test, kind: str) -> str:
    if kind == "compare_along":
        return (
            f"{test.name} compares two groups once; a compare_along question compares curves, which "
            "needs a cluster permutation test (not available yet). Ask study.compare(...) with "
            "subset={<along>: <coordinate>} to test one coordinate."
        )
    return (
        f"{test.name} compares pairs of groups, but a distribution question has no pairs: ask "
        "study.compare(...) instead."
    )


def _fitting_tests(design: Design, key: str, assume_independent: bool) -> list[str]:
    names = []
    for t in TESTS.values():
        if key not in t.designs:
            continue
        if t.ordered_unit == "only" and (not design.ordered_unit or assume_independent):
            continue
        if t.ordered_unit == "refuse" and design.ordered_unit and not assume_independent:
            continue
        if t.function is None:
            if not fitting_estimators("pair", key, design):
                continue
        elif design.scale not in t.scales or (t.binary is not None and t.binary != design.binary):
            continue
        names.append(t.name)
    return names


def _check_requirements(test: Test, question, design: Design, params: dict, assume_independent: bool) -> str:
    key = design_key(design)
    others = _fitting_tests(design, key, assume_independent)
    if key not in test.designs:
        raise ValueError(
            f"{test.name} is for {' or '.join(test.designs)} comparisons, but {design.by!r} is a "
            f"{factor_words(design)}. Tests for this design: {others}."
        )
    if test.ordered_unit == "only":
        if not design.ordered_unit:
            raise ValueError(
                f"{test.name} is for serially correlated observations (an ordered unit, e.g. "
                f"unit='time'); the unit here is the level {design.unit!r}. Use paired_ttest."
            )
        if assume_independent:
            raise ValueError(
                f"{test.name} already accounts for serial correlation: drop assume_independent=True, or "
                "use paired_ttest."
            )
    elif design.ordered_unit and not assume_independent:
        raise ValueError(
            f"{test.name} assumes independent observations, but the observations are positions along "
            f"{design.unit!r}, which are serially correlated ({serial_summary(question)}). Use ttest_ess "
            "(it uses the effective sample size), or pass assume_independent=True if the positions are "
            "independent (it is recorded in the result)."
        )
    if test.function is None:
        est = get_estimator(params["estimator"])
        if est.family != "pair":
            raise ValueError(
                f"The bootstrap test needs a pair estimator; {est.name} is a per-group estimate. Pair "
                f"estimators for this design: {fitting_estimators('pair', key, design)}."
            )
        return key  # the estimator checks the rest (compute_estimate)
    if test.binary is True and not design.binary:
        raise ValueError(
            f"{test.name} needs a binary outcome (True / False), but {design.outcome!r} isn't binary here"
            + (" (reducing it turned it into proportions or counts)." if design.scale == "ratio" else ".")
            + f" Tests for this design: {others}."
        )
    if test.binary is False and design.binary:
        raise ValueError(
            f"{design.outcome!r} is binary: {test.name} doesn't suit it. Tests that do: {others}."
        )
    if design.scale not in test.scales:
        raise ValueError(scale_refusal(test.name, test.scales, design, others, "Tests"))
    return key


def _check_offset(test: Test, params: dict, offset: float | None) -> float:
    if test.function is None:
        flip = get_estimator(params["estimator"]).flip
        null = _NULLS.get(flip, 0.0)
        offset = null if offset is None else offset
    elif not test.offset:
        if offset not in (None, 0):
            raise ValueError(f"{test.name} tests equal proportions and takes no `offset`. Remove it.")
        return 0.0
    offset = 0.0 if offset is None else offset
    if isinstance(offset, bool) or not isinstance(offset, (int, float, np.integer, np.floating)):
        raise TypeError(f"`offset` must be a number, got {offset!r}.")
    if not np.isfinite(offset):
        raise ValueError(f"`offset` must be finite, got {offset!r}.")
    return float(offset)


def _check_numeric(name: str, data: pd.DataFrame, outcome: str) -> None:
    if not (pd.api.types.is_numeric_dtype(data[outcome]) or pd.api.types.is_bool_dtype(data[outcome])):
        raise ValueError(
            f"{name} needs numeric values; {outcome!r} holds {data[outcome].dtype} values. Ordinal "
            "categories stored as labels are not supported yet: store them as integers (1, 2, 3, ...)."
        )


def _effect_sizes(test: Test, key: str, design: Design, asked, assume_independent: bool) -> dict:
    """`{name: ci}`: the effect sizes to add and their interval (`"analytic"` or None)."""
    if asked is None:
        names = [n for n in test.effect_sizes if estimator_fits(get_estimator(n), key, design)]
    else:
        names = [asked] if isinstance(asked, str) else list(asked)
        if len(set(names)) != len(names):
            raise ValueError(f"`effect_sizes` lists a name twice: {names}.")
    out = {}
    for n in names:
        est = get_estimator(n)
        if est.family != "pair":
            raise ValueError(
                f"{n} is a per-group estimate, not an effect size of a pair: ask q.estimate({n!r}). Effect "
                f"sizes for this design: {fitting_estimators('pair', key, design)}."
            )
        serial_ok = not design.ordered_unit or est.n_eff_interval or assume_independent
        out[n] = "analytic" if est.has_interval(key) and serial_ok else None
    return out


# ---------------------------------------------------------------------------
# Computing.
# ---------------------------------------------------------------------------


def _samples(question, design: Design, a, b) -> tuple[np.ndarray, np.ndarray]:
    pair = question.pair_data(a, b)
    if design.paired:
        return pair[a].to_numpy(dtype=float), pair[b].to_numpy(dtype=float)
    by, outcome = design.by, design.outcome
    return (
        pair.loc[pair[by] == a, outcome].to_numpy(dtype=float),
        pair.loc[pair[by] == b, outcome].to_numpy(dtype=float),
    )


def _engine_rows(question, design: Design, test: Test, alternative: str, offset: float, params: dict):
    rows = []
    kwargs = {"alternative": alternative, **params}
    if test.offset:
        kwargs["offset"] = offset
    for a, b in design.pairs:
        x, y = _samples(question, design, a, b)
        res = test.function(x, y, **kwargs)
        row: dict[str, Any] = {"a": a, "b": b, "statistic": res.statistic}
        if res.df is not None:
            row["df"] = res.df
        if res.n_eff is not None:
            row["n_eff"] = res.n_eff
        row["p"] = res.p_value
        if design.paired:
            row["n"] = int(res.n)
        else:
            row["n_a"], row["n_b"] = (int(s) for s in res.group_sizes)
        rows.append(row)
    return pd.DataFrame(rows)


def _bootstrap(question, design: Design, params, offset, alternative, alpha, assume_independent):
    estimator, interval = params["estimator"], params["interval"]
    frame, method, kept = compute_estimate(
        question,
        estimator,
        ci="bootstrap",
        confidence=1 - alpha,
        n_boot=params["n_boot"],
        seed=params["seed"],
        interval=interval,
        replicates=params["replicates"],
        assume_independent=assume_independent,
        return_draws=True,
    )
    p_values, draws_rows = [], []
    for row, (draws, acceleration) in zip(frame.to_dict("records"), kept, strict=True):
        estimate = row["estimate"]
        if not np.isfinite(estimate) or draws.size == 0:
            p_values.append(np.nan)
        else:
            p_values.append(
                engine.bootstrap_pvalue(draws, offset, alternative, interval, estimate, acceleration)
            )
        draws_rows.append(
            pd.DataFrame({"a": row["a"], "b": row["b"], "draw": np.arange(draws.size), "value": draws})
        )
    counts = [c for c in ("n", "n_a", "n_b") if c in frame.columns]
    table = frame[["a", "b"]].copy()
    table["p"] = p_values
    for c in counts:
        table[c] = frame[c].to_numpy()
    table[estimator] = frame["estimate"].to_numpy()
    table[f"{estimator}_ci_low"] = frame["ci_low"].to_numpy()
    table[f"{estimator}_ci_high"] = frame["ci_high"].to_numpy()
    for c in _DIAGNOSTICS:
        table[c] = frame[c].to_numpy()
    boot = {k: method[k] for k in ("estimator", "interval", "n_boot", "seed", "replicates")}
    draws = (
        pd.concat(draws_rows, ignore_index=True)
        if draws_rows
        else pd.DataFrame(columns=["a", "b", "draw", "value"])
    )
    return table, boot, draws
