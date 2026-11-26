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
from ..estimates.run import group_samples
from .registry import TESTS, Test, get

if TYPE_CHECKING:
    from ..questions import Design, Question

__all__ = ["ALTERNATIVES", "CLUSTER_FAMILIES", "cluster_correction", "compute_test", "correction_columns"]

CLUSTER_FAMILIES = ("cluster", "pair")
_TAILS = {"two-sided": 0, "greater": 1, "less": -1}
_EFFECT_FAMILY = {"pairwise": "pair", "omnibus": "omnibus"}

ALTERNATIVES = ("two-sided", "greater", "less")
_NULLS = {"negate": 0.0, "complement": 0.5, "reciprocal": 1.0}
_DIAGNOSTICS = ("bias", "se", "bias_se_ratio", "z0")


def compute_test(
    question: Question,
    name: str,
    alternative: str = "two-sided",
    offset: float | None = None,
    effect_sizes: str | tuple[str, ...] | list[str] | None = None,
    correction: str | None = None,
    alpha: float = 0.05,
    assume_independent: bool = False,
    **params: Any,
) -> tuple[pd.DataFrame, dict, dict[str, pd.DataFrame]]:
    """
    Runs test `name` on `question`. See `Question.test` for the parameters.

    Returns
    -------
    (table, method, extras): tuple
        Pairwise: one row per pair (`a - b`): statistic, p, corrected p, verdict, counts and effect
        sizes. Omnibus: one row. Cluster: one row per cluster of each pair. Normality: one row per group
        or pair. `method` records the test and every setting used; `extras` holds further tables
        (`draws`; `pairs`, `curve` and `null` for clusters).

    Raises
    ------
    ValueError
        When the test doesn't suit the question (kind, design, scale, binary outcome, ordered unit, number
        of groups) or a setting is invalid, naming what to use instead.
    """
    test = get(name)
    params = _check_params(test, params)
    correction = test.correction if correction is None else correction
    _check_settings(alternative, correction, alpha)
    if test.result in ("omnibus", "normality") and alternative != "two-sided":
        raise ValueError(f"{name} has no direction: it is always two-sided. Remove `alternative`.")
    if question.kind not in test.answers:
        raise ValueError(_kind_refusal(test, question.kind))
    design = question.design
    check_assume_independent(design, assume_independent)
    key = _check_requirements(test, question, design, params, assume_independent)
    offset = _check_offset(test, params, offset)
    _check_numeric(name, question.data, design.outcome)
    sizes = _effect_sizes(test, key, design, effect_sizes, assume_independent)

    extras: dict[str, pd.DataFrame] = {}
    boot_method: dict = {}
    if test.result == "omnibus":
        table = _omnibus_row(question, design, test)
    elif test.result == "cluster":
        table, extras = _cluster_rows(question, design, test, alternative, params)
    elif test.result == "normality":
        table = _normality_rows(question, design, test)
    elif test.function is None:
        table, boot_method, draws = _bootstrap(
            question, design, params, offset, alternative, alpha, assume_independent
        )
        extras["draws"] = draws
    else:
        table = _engine_rows(question, design, test, alternative, offset, params)
    confidence = 1 - alpha
    effect_methods = {}
    for size, ci in sizes.items():
        frame, _ = compute_estimate(
            question, size, ci=ci, confidence=confidence, assume_independent=assume_independent
        )
        if len(frame) != len(table):  # pragma: no cover
            raise RuntimeError("Effect-size rows don't line up with the test's rows.")
        if "a" in table.columns and frame[["a", "b"]].values.tolist() != table[["a", "b"]].values.tolist():
            raise RuntimeError("Effect-size rows don't line up with the test's pairs.")  # pragma: no cover
        table[size] = frame["estimate"].to_numpy()
        if ci is not None:
            table[f"{size}_ci_low"] = frame["ci_low"].to_numpy()
            table[f"{size}_ci_high"] = frame["ci_high"].to_numpy()
        effect_methods[size] = ci

    p = table["p"].to_numpy(dtype=float)
    if test.result == "cluster":
        (corrected, significant), family = cluster_correction(
            table, extras["pairs"], correction, alpha, "cluster"
        )
    else:
        (corrected, significant), family = correction_columns(p, correction, alpha)
        if test.result == "normality":
            family["family"] = "groups" if "a" not in table.columns else "pairs"
        elif test.result == "omnibus":
            family["family"] = "tests"
    position = list(table.columns).index("p") + 1
    table.insert(position, "p_corrected", corrected)
    table.insert(position + 1, "significant", significant)

    method: dict[str, Any] = {"test": name, "design": key}
    if test.result in ("pairwise", "cluster"):
        method["alternative"] = alternative
    if test.offset or test.function is None:
        method["offset"] = offset
    method.update({k: v for k, v in params.items() if k not in boot_method and k != "replicates"})
    method.update(boot_method)
    if test.result in ("pairwise", "omnibus"):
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


def cluster_correction(
    table: pd.DataFrame, pairs: pd.DataFrame, method: str, alpha: float, family: str
) -> tuple[tuple[np.ndarray, np.ndarray], dict]:
    """
    Corrected p values of the clusters of a cluster test, for one of two families.

    !!! note "Technical details"
        Within a pair, the permutation test already controls the family-wise error along the axis (each
        cluster is read against the largest cluster of each permutation); what is left is the number of
        pairs.

        - `"cluster"`: every cluster of every pair, pooled and corrected together; pairs without
          clusters add nothing.
        - `"pair"`: one p per pair (its smallest cluster p, 1 without any cluster), corrected across
          every pair tested. Each cluster's corrected p is `max(its pair's corrected p, its own p)`: a
          cluster is significant when its pair passes and its own p is within `alpha`.

    Parameters
    ----------
    table: pd.DataFrame
        One row per cluster: `a`, `b`, `p`.
    pairs: pd.DataFrame
        One row per pair tested: `a`, `b`.
    """
    if family not in CLUSTER_FAMILIES:
        raise ValueError(f"Unknown family {family!r}. Choose from {list(CLUSTER_FAMILIES)}.")
    p = table["p"].to_numpy(dtype=float)
    if family == "cluster":
        corrected, significant = engine.correct_pvalues(p, method, alpha)
        size = int(np.sum(~np.isnan(p)))
    else:
        keys = list(zip(pairs["a"], pairs["b"], strict=True))
        smallest = []
        for a, b in keys:
            own = p[(table["a"] == a).to_numpy() & (table["b"] == b).to_numpy()]
            own = own[~np.isnan(own)]
            smallest.append(float(own.min()) if own.size else 1.0)
        pair_corrected, _ = engine.correct_pvalues(np.array(smallest), method, alpha)
        by_pair = dict(zip(keys, pair_corrected, strict=True))
        floor = np.array([by_pair[(a, b)] for a, b in zip(table["a"], table["b"], strict=True)], dtype=float)
        corrected = np.maximum(p, floor) if p.size else p
        significant = corrected <= alpha
        size = len(keys)
    out = {"method": method, "alpha": alpha, "family": family, "size": size}
    return (np.asarray(corrected, dtype=float), np.asarray(significant, dtype=bool)), out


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
    if test.result == "cluster":
        return (
            f"{test.name} compares curves along a dimension: ask study.compare_along(outcome, by=..., "
            f"along=...) instead of a {kind} question."
        )
    if kind == "compare_along":
        return (
            f"{test.name} compares groups once; a compare_along question compares curves: use "
            "cluster_permutation, or ask study.compare(...) with subset={<along>: <coordinate>} to test "
            "one coordinate."
        )
    what = "pairs of groups" if test.result == "pairwise" else "groups"
    return (
        f"{test.name} compares {what}, but a distribution question has no factor to compare: ask "
        "study.compare(...) instead, or a normality test (shapiro, normaltest)."
    )


def _key(design: Design) -> str:
    return "any" if design.paired is None else design_key(design)


def _fitting_tests(design: Design, key: str, assume_independent: bool, result: str) -> list[str]:
    """Tests producing `result` (pairwise, omnibus, ...) that suit the design."""
    names = []
    for t in TESTS.values():
        if t.result != result or key not in t.designs or design.kind not in t.answers:
            continue
        if t.result == "omnibus" and len(design.groups) < t.min_groups:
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
    key = _key(design)
    others = _fitting_tests(design, key, assume_independent, test.result)
    if key not in test.designs:
        raise ValueError(
            f"{test.name} is for {' or '.join(test.designs)} comparisons, but {design.by!r} is a "
            f"{factor_words(design)}. Tests for this design: {others}."
        )
    if test.result == "omnibus" and len(design.groups) < test.min_groups:
        raise ValueError(
            f"{test.name} needs at least {test.min_groups} groups, but {design.by!r} has "
            f"{len(design.groups)}. Tests for this design: {others}."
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
            what = " tests equal proportions and" if test.name == "mcnemar" else ""
            raise ValueError(f"{test.name}{what} takes no `offset`. Remove it.")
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
    family = _EFFECT_FAMILY.get(test.result)
    if family is None:
        if asked not in (None, (), []):
            raise ValueError(
                f"{test.name} reports no effect sizes: remove `effect_sizes` and ask q.estimate(...)."
            )
        return {}
    if asked is None:
        names = [n for n in test.effect_sizes if estimator_fits(get_estimator(n), key, design)]
    else:
        names = [asked] if isinstance(asked, str) else list(asked)
        if len(set(names)) != len(names):
            raise ValueError(f"`effect_sizes` lists a name twice: {names}.")
    out = {}
    for n in names:
        est = get_estimator(n)
        if est.family != family:
            kinds = {"group": "a per-group", "pair": "a pair", "omnibus": "an omnibus"}
            raise ValueError(
                f"{n} is {kinds[est.family]} estimate, not an effect size of {test.name}: ask "
                f"q.estimate({n!r}). Effect sizes for this test: {fitting_estimators(family, key, design)}."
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


def _omnibus_row(question, design: Design, test: Test) -> pd.DataFrame:
    samples, _ = group_samples(question)
    res = test.function(np.column_stack(samples) if design.paired else samples)
    row: dict[str, Any] = {"statistic": res.statistic}
    if isinstance(res.df, tuple):
        row["df1"], row["df2"] = res.df
    elif res.df is not None:
        row["df"] = res.df
    row["p"] = res.p_value
    row["n"], row["k"] = int(res.n), len(samples)
    return pd.DataFrame([row])


def _curves(frame: pd.DataFrame, keys: list[str], along: str, column: Any, coords) -> np.ndarray:
    """Units x coordinates, columns in `along` order."""
    wide = frame.pivot_table(index=keys, columns=along, values=column, aggfunc="first")
    return wide.reindex(columns=list(coords)).to_numpy(dtype=float)


def _cluster_rows(question, design: Design, test: Test, alternative: str, params: dict):
    keys = list(question._resolved_once().unit_keys)
    coords = list(design.along_coordinates)
    rows, pair_rows, curves, nulls = [], [], [], []
    for a, b in design.pairs:
        pair = question.pair_data(a, b)
        if design.paired:
            x = _curves(pair, keys, design.along, a, coords)
            y = _curves(pair, keys, design.along, b, coords)
        else:
            x = _curves(pair[pair[design.by] == a], keys, design.along, design.outcome, coords)
            y = _curves(pair[pair[design.by] == b], keys, design.along, design.outcome, coords)
        res = test.function(
            x,
            y,
            paired=design.paired,
            n_permutations=params["n_permutations"],
            cluster_alpha=params["cluster_alpha"],
            tail=_TAILS[alternative],
            seed=params["seed"],
        )
        counts = {"n": res.n} if design.paired else dict(zip(("n_a", "n_b"), res.group_sizes, strict=True))
        pair_rows.append(
            {
                "a": a,
                "b": b,
                "n_clusters": len(res.clusters),
                **counts,
                "threshold": res.threshold,
                "n_permutations": res.n_permutations,
                "exact": res.exact,
            }
        )
        for (start, stop), mass, p in zip(res.clusters, res.masses, res.p_values, strict=True):
            rows.append(
                {
                    "a": a,
                    "b": b,
                    "start": coords[start],
                    "stop": coords[stop - 1],
                    "n_coordinates": stop - start,
                    "mass": float(mass),
                    "p": float(p),
                    **counts,
                }
            )
        curves.append(pd.DataFrame({"a": a, "b": b, design.along: coords, "t": res.t_obs}))
        nulls.append(
            pd.DataFrame({"a": a, "b": b, "permutation": np.arange(res.null.size), "mass": res.null})
        )
    count_cols = ["n"] if design.paired else ["n_a", "n_b"]
    columns = ["a", "b", "start", "stop", "n_coordinates", "mass", "p", *count_cols]
    table = pd.DataFrame(rows, columns=columns)
    extras = {
        "pairs": pd.DataFrame(pair_rows),
        "curve": pd.concat(curves, ignore_index=True),
        "null": pd.concat(nulls, ignore_index=True),
    }
    return table, extras


def _normality_rows(question, design: Design, test: Test) -> pd.DataFrame:
    rows = []
    if design.kind == "compare" and design.paired:
        for a, b in design.pairs:
            pair = question.pair_data(a, b)
            res = test.function(pair[a].to_numpy(dtype=float) - pair[b].to_numpy(dtype=float))
            rows.append({"a": a, "b": b, "statistic": res.statistic, "p": res.p_value, "n": int(res.n)})
        return pd.DataFrame(rows)
    data = question.data
    groups = list(design.groups) if design.by is not None else [None]
    for g in groups:
        values = data[design.outcome] if g is None else data.loc[data[design.by] == g, design.outcome]
        res = test.function(values.to_numpy(dtype=float))
        row = {} if g is None else {design.by: g}
        row.update({"statistic": res.statistic, "p": res.p_value, "n": int(res.n)})
        rows.append(row)
    return pd.DataFrame(rows)
