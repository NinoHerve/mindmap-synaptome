"""
Running an estimator on a question: checks the estimator against the question's design, then computes
one row per group or per pair (and per `along` coordinate), with an analytic or bootstrap interval.
Returns plain data; `results.estimate` wraps it in an `EstimateResult`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .. import engine
from ..questions.resolve import resolve
from .registry import Estimator, get
from .requirements import (
    check_assume_independent,
    design_key,
    factor_words,
    fitting_estimators,
    scale_refusal,
    serial_summary,
)

if TYPE_CHECKING:
    from ..questions import Question

__all__ = ["CI_METHODS", "compute_estimate", "group_samples"]

CI_METHODS = ("analytic", "bootstrap", None)


def compute_estimate(
    question: Question,
    name: str,
    ci: str | None = "analytic",
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int | None = 0,
    interval: str = "bca",
    replicates: str | bool | None = None,
    assume_independent: bool = False,
    return_draws: bool = False,
) -> tuple[pd.DataFrame, dict] | tuple[pd.DataFrame, dict, list]:
    """
    Computes estimator `name` on `question`. See `Question.estimate` for the parameters.

    Parameters
    ----------
    return_draws: bool, optional
        Also return, per row of the table, the bootstrap draws and the BCa acceleration (`ci="bootstrap"`
        only), for the bootstrap test.

    Returns
    -------
    (table, method[, draws]): tuple
        One row per group or per pair (`a - b`), and per `along` coordinate; `method` records the
        estimator and every setting used; `draws` is a list of `(draws, acceleration)`, one per row.

    Raises
    ------
    ValueError
        When the estimator doesn't suit the question (design, scale, binary outcome, ordered unit) or the
        settings are invalid, naming what to use instead.
    """
    est = get(name)
    _check_settings(ci, confidence, n_boot, interval)
    design = question.design
    check_assume_independent(design, assume_independent)
    key = _check_requirements(est, question, design, ci, interval, assume_independent)
    if est.family == "omnibus" and replicates not in (None, False):
        raise ValueError(f"Upstream replicates aren't supported for omnibus estimators ({name}) yet.")
    replicate = None if est.family == "omnibus" else _replicate_variable(question, ci, replicates)
    draws_table = _replicate_table(question, replicate) if replicate else None

    data = question.data
    outcome = design.outcome
    if not (pd.api.types.is_numeric_dtype(data[outcome]) or pd.api.types.is_bool_dtype(data[outcome])):
        raise ValueError(
            f"{name} needs numeric values; {outcome!r} holds {data[outcome].dtype} values. Ordinal "
            "categories "
            f"stored as labels are not supported yet: store them as integers (1, 2, 3, ...)."
        )
    function = est.functions[key]
    settings = {
        "ci": ci,
        "confidence": confidence,
        "n_boot": n_boot,
        "seed": seed,
        "interval": interval,
        "n_eff": design.ordered_unit and not assume_independent,
    }
    kept: list = []
    coords = list(design.along_coordinates) if design.along else [None]
    rows = []
    if est.family == "group":
        groups = list(design.groups) if design.by else [None]
        for g in groups:
            for c in coords:
                x = _values(_select(data, design, g, c), outcome)
                row = {design.by: g} if design.by else {}
                if design.along:
                    row[design.along] = c
                draws = _group_draws(draws_table, question, design, function, g, c) if replicate else None
                row.update(_estimate_row(est, key, function, (x,), False, settings, draws, kept))
                row["n"] = int(x.size)
                rows.append(row)
    elif est.family == "omnibus":
        for c in coords:
            samples, n = group_samples(question, c)
            row = {design.along: c} if design.along else {}
            row.update(_estimate_row(est, key, function, samples, design.paired, settings, None, kept))
            row["n"], row["k"] = n, len(samples)
            rows.append(row)
    else:
        for a, b in design.pairs:
            pair = question.pair_data(a, b)
            for c in coords:
                part = pair if c is None else pair[pair[design.along] == c]
                row = {"a": a, "b": b}
                if design.along:
                    row[design.along] = c
                if design.paired:
                    samples = (_values(part, a), _values(part, b))
                    counts = {"n": len(part)}
                else:
                    samples = (
                        _values(part[part[design.by] == a], outcome),
                        _values(part[part[design.by] == b], outcome),
                    )
                    counts = {"n_a": int(samples[0].size), "n_b": int(samples[1].size)}
                draws = (
                    _pair_draws(draws_table, question, design, function, a, b, c, part) if replicate else None
                )
                row.update(_estimate_row(est, key, function, samples, design.paired, settings, draws, kept))
                row.update(counts)
                rows.append(row)
    table = pd.DataFrame(rows)
    method = {
        "estimator": name,
        "family": est.family,
        "design": key,
        "ci": ci,
        "confidence": confidence if ci else None,
        "interval": interval if ci == "bootstrap" else None,
        "n_boot": n_boot if ci == "bootstrap" and not replicate else None,
        "seed": seed if ci == "bootstrap" and not replicate else None,
        "replicates": replicate,
    }
    if assume_independent:
        method["assume_independent"] = True
    if return_draws:
        return table, method, kept
    return table, method


# ---------------------------------------------------------------------------
# Checks.
# ---------------------------------------------------------------------------


def _check_settings(ci, confidence, n_boot, interval) -> None:
    if ci not in CI_METHODS:
        raise ValueError(f"Unknown ci={ci!r}. Choose 'analytic', 'bootstrap' or None (no interval).")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 < confidence < 1:
        raise ValueError(f"`confidence` must be a number between 0 and 1 (e.g. 0.95), got {confidence!r}.")
    if ci == "bootstrap":
        if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot < 2:
            raise ValueError(f"`n_boot` must be an integer of at least 2, got {n_boot!r}.")
        if interval not in engine.BOOTSTRAP_INTERVALS:
            raise ValueError(
                f"Unknown interval {interval!r}. Choose from {list(engine.BOOTSTRAP_INTERVALS)}."
            )


def _check_requirements(est: Estimator, question, design, ci, interval, assume_independent=False) -> str:
    """Returns the key of the function to use: `"any"`, `"paired"` or `"independent"`."""
    kind = question.kind
    if est.family in ("pair", "omnibus"):
        if kind == "distribution":
            what = "pairs of groups" if est.family == "pair" else "groups"
            raise ValueError(
                f"{est.name} compares {what}, but a distribution question has no factor to compare: ask "
                f"study.compare(...) instead, or use a per-group estimator (mean, median, proportion)."
            )
        key = design_key(design)
        if est.family == "omnibus" and len(design.groups) < est.min_groups:
            raise ValueError(
                f"{est.name} needs at least {est.min_groups} groups, but {design.by!r} has "
                f"{len(design.groups)}: use a pair estimator."
            )
        if key not in est.designs:
            others = fitting_estimators(est.family, key, design)
            raise ValueError(
                f"{est.name} is for {' or '.join(est.designs)} comparisons, but {design.by!r} is a "
                f"{factor_words(design)}. Estimators for this design: {others}."
            )
    else:
        key = "any"
    if est.binary is True and not design.binary:
        raise ValueError(
            f"{est.name} needs a binary outcome (True / False), but {design.outcome!r} isn't binary here"
            + (" (reducing it turned it into proportions or counts)." if design.scale == "ratio" else ".")
        )
    if est.binary is not True and design.binary:
        instead = {"group": "proportion", "pair": "prop_diff or odds_ratio"}.get(
            est.family, "a pair estimator"
        )
        raise ValueError(f"{design.outcome!r} is binary: {est.name} doesn't suit it. Use {instead}.")
    if design.scale not in est.scales_for(key):
        others = fitting_estimators(est.family, key, design)
        message = scale_refusal(est.name, est.scales_for(key), design, others, "Estimators")
        groups = fitting_estimators("group", "any", design) if est.family == "pair" and not others else []
        if groups:
            message += f" Per-group estimators that suit them: {groups}."
        raise ValueError(message)
    if design.ordered_unit and not assume_independent:
        override = (
            "or pass assume_independent=True if the positions are independent (it is recorded in the result)."
        )
        if ci == "bootstrap":
            raise ValueError(
                f"The observations are positions along {design.unit!r}, which are serially correlated "
                f"({serial_summary(question)}): resampling them one by one would understate the "
                "uncertainty. Use ci='analytic' with mean or mean_diff (they use the effective sample "
                f"size), ci=None, {override}"
            )
        if ci == "analytic" and not est.n_eff_interval:
            raise ValueError(
                f"{est.name}'s interval assumes independent observations, but positions along "
                f"{design.unit!r} are serially correlated ({serial_summary(question)}). Use mean or "
                f"mean_diff (interval with the effective sample size), ci=None for the estimate alone, "
                f"{override}"
            )
    if ci == "analytic" and not est.has_interval(key):
        raise ValueError(f"{est.name} has no analytic interval: use ci='bootstrap' (seeded), or ci=None.")
    if ci == "bootstrap" and interval == "basic" and est.bounded:
        raise ValueError(
            f"The basic bootstrap interval can fall outside {est.name}'s range: use interval='bca' or "
            f"'percentile'."
        )
    return key


def _replicate_variable(question, ci, replicates) -> str | None:
    study, outcome = question.study, question.outcome
    found = [v.name for v in study.variables.replicates(outcome) if v.replicate_dim.kind == "replicate"]
    if replicates is False or (ci != "bootstrap" and replicates is None):
        return None
    if ci != "bootstrap":
        raise ValueError("`replicates=` only applies with ci='bootstrap'.")
    if isinstance(replicates, str):
        if replicates not in found:
            raise ValueError(
                f"{replicates!r} isn't a replicate variable of {outcome!r}. Replicates: {found}."
            )
        return replicates
    if replicates is not None:
        raise TypeError("`replicates` must be a variable name, None (automatic) or False (resample).")
    if len(found) > 1:
        raise ValueError(f"{outcome!r} has several replicate variables {found}: pick one with replicates=...")
    return found[0] if found else None


# ---------------------------------------------------------------------------
# Values and draws.
# ---------------------------------------------------------------------------


def group_samples(question, coord=None) -> tuple[list[np.ndarray], int]:
    """
    One sample per group of the question's factor (at one `along` coordinate), for omnibus statistics.
    Paired: the units observed in every group, as matched arrays; independent: each group's values.

    Returns
    -------
    (samples, n): the samples in group order, and the units used (paired) or values in all (independent).
    """
    design = question.design
    data = _select(question.data, design, None, coord)
    by, outcome = design.by, design.outcome
    if design.paired:
        keys = _unit_keys(question)
        wide = data.pivot_table(index=keys, columns=by, values=outcome, aggfunc="first", observed=True)
        wide = wide.reindex(columns=list(design.groups)).astype(float).dropna()
        return [wide[g].to_numpy(dtype=float) for g in design.groups], len(wide)
    samples = [_values(data[data[by] == g], outcome) for g in design.groups]
    samples = [x[np.isfinite(x)] for x in samples]
    return samples, int(sum(x.size for x in samples))


def _values(frame: pd.DataFrame, column: Any) -> np.ndarray:
    return frame[column].to_numpy(dtype=float)


def _select(data, design, group, coord) -> pd.DataFrame:
    mask = np.ones(len(data), dtype=bool)
    if design.by is not None and group is not None:
        mask &= (data[design.by] == group).to_numpy()
    if coord is not None:
        mask &= (data[design.along] == coord).to_numpy()
    return data[mask]


def _replicate_table(question, name: str) -> pd.DataFrame:
    var = question.study.variables[name]
    draw_dim = var.replicate_dim.name
    resolved = resolve(
        question.study,
        question.kind,
        name,
        subset=question.subset,
        reduce=question.reduce,
        unit=question.unit,
        keep=(draw_dim,),
        **question._resolve_roles(),
    )
    return resolved.table.rename(columns={draw_dim: "_draw", name: "_value"})


def _draw_matrix(table, keys, design, group, coord) -> pd.DataFrame:
    """Units x draws, for one group (and coordinate)."""
    rows = _select(table, design, group, coord)
    return rows.pivot_table(index=keys, columns="_draw", values="_value", aggfunc="first")


def _group_draws(table, question, design, function, group, coord) -> np.ndarray:
    keys = _unit_keys(question)
    units = _select(question.data, design, group, coord)[keys].drop_duplicates()
    matrix = _draw_matrix(table, keys, design, group, coord)
    matrix = matrix.reindex(_index(units, keys))
    return np.array([function(_finite(matrix[d].to_numpy(dtype=float))) for d in matrix.columns])


def _pair_draws(table, question, design, function, a, b, coord, part) -> np.ndarray:
    keys = _unit_keys(question)
    ma = _draw_matrix(table, keys, design, a, coord)
    mb = _draw_matrix(table, keys, design, b, coord)
    if design.paired:
        index = _index(part[keys].drop_duplicates(), keys)
        ma, mb = ma.reindex(index), mb.reindex(index)
        draws_ids = [d for d in ma.columns if d in mb.columns]
        return np.array(
            [function(ma[d].to_numpy(dtype=float), mb[d].to_numpy(dtype=float)) for d in draws_ids]
        )
    draws_ids = [d for d in ma.columns if d in mb.columns]
    return np.array(
        [
            function(_finite(ma[d].to_numpy(dtype=float)), _finite(mb[d].to_numpy(dtype=float)))
            for d in draws_ids
        ]
    )


def _unit_keys(question) -> list[str]:
    return list(question._resolved_once().unit_keys)


def _index(units: pd.DataFrame, keys: list[str]) -> pd.Index:
    return pd.MultiIndex.from_frame(units[keys]) if len(keys) > 1 else pd.Index(units[keys[0]])


def _finite(x: np.ndarray) -> np.ndarray:
    return x[np.isfinite(x)]


def _estimate_row(
    est: Estimator,
    key: str,
    function: Callable,
    samples: Sequence[np.ndarray],
    paired: bool,
    settings: dict,
    draws: np.ndarray | None,
    kept: list,
) -> dict:
    estimate = float(function(*samples))
    row: dict[str, Any] = {"estimate": estimate}
    ci, level = settings["ci"], settings["confidence"]
    n_eff = None
    if settings["n_eff"] and est.n_eff_interval:
        series = samples[0] if len(samples) == 1 else samples[0] - samples[1]
        n_eff = engine.effective_sample_size(series)
    if ci == "analytic":
        kwargs = {"level": level} if n_eff is None else {"level": level, "n_eff": n_eff}
        low, high = est.intervals[key](*samples, **kwargs)
        row.update(ci_low=float(low), ci_high=float(high))
    elif ci == "bootstrap":
        interval = settings["interval"]
        if not np.isfinite(estimate):
            row.update(ci_low=np.nan, ci_high=np.nan)
            row.update(dict.fromkeys(("bias", "se", "bias_se_ratio", "z0"), np.nan))
            kept.append((np.full(0, np.nan), 0.0))
            return row
        acceleration = 0.0
        if draws is None:
            draws = engine.bootstrap_draws(
                function, *samples, paired=paired, n_boot=settings["n_boot"], seed=settings["seed"]
            )
            if interval == "bca":
                acceleration = engine.jackknife_acceleration(
                    *engine.jackknife_values(function, *samples, paired=paired)
                )
        low, high = engine.bootstrap_interval(draws, estimate, level, interval, acceleration)
        row.update(ci_low=float(low), ci_high=float(high))
        row.update(engine.bootstrap_bias(draws, estimate))
        kept.append((np.asarray(draws, dtype=float), acceleration))
    if n_eff is not None:
        row["n_eff"] = n_eff
    return row
