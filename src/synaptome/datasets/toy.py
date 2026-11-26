"""
Toy studies with planted effects, one per study type of DESIGN.md section 13.

Every generator returns a new, fully defined `Study` (no definition is inferred) built from a seeded
random generator: the same arguments always give the same study. Each plants at least one real effect
and one null effect, listed in its docstring and stored in `study.info.extra["planted"]`, so tests and
tutorials can read the truth from the study instead of hard-coding it.

A planted entry is a plain dict, shaped like the question that would recover it:

- `outcome`, `by`: the variable compared and the factor it is compared across;
- `contrast`: `[a, b]`, the effect being `a - b`;
- `statistic`: what `value` measures (`"mean_diff"`: difference of the group means, after `reduce`);
- `value`: the true value (0.0 for a null effect), or a list with one value per coordinate of `along`;
- optional: `subset`, `reduce`, `unit`, `along` + `coordinates`, `n` (units with both groups), `note`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..study import Dim, Study

__all__ = [
    "case_control",
    "crossed",
    "crossover",
    "longitudinal",
    "method_comparison",
    "repeated_trials",
    "simulation_benchmark",
    "timepoint_pairing",
]


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


def _check_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"`{name}` must be an integer of at least {minimum}, got {value!r}.")
    return int(value)


def _check_float(name: str, value: Any, low: float | None = None, high: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"`{name}` must be a number, got {value!r}.")
    value = float(value)
    if not np.isfinite(value) or (low is not None and value < low) or (high is not None and value > high):
        bounds = f"in [{low}, {high}]" if low is not None and high is not None else f"at least {low}"
        raise ValueError(f"`{name}` must be a finite number {bounds}, got {value!r}.")
    return value


def _ids(prefix: str, n: int) -> list[str]:
    width = max(2, len(str(n)))
    return [f"{prefix}{i:0{width}d}" for i in range(1, n + 1)]


def _planted(
    outcome: str,
    by: str,
    contrast: Sequence[str],
    value: float | Sequence[float],
    statistic: str = "mean_diff",
    **optional: Any,
) -> dict:
    entry: dict[str, Any] = {
        "outcome": outcome,
        "by": by,
        "contrast": list(contrast),
        "statistic": statistic,
        "value": [float(v) for v in value] if isinstance(value, (list, tuple, np.ndarray)) else float(value),
    }
    entry.update({k: v for k, v in optional.items() if v is not None})
    return entry


def _study(title: str, description: str, generator: str, parameters: Mapping, planted: list[dict]) -> Study:
    study = Study(title, description=description, keywords=["toy study", "synthetic"], status="completed")
    study.info.extra = {
        "generator": {"name": f"synaptome.datasets.{generator}", "parameters": dict(parameters)},
        "planted": planted,
    }
    return study


def _grid(**axes: Sequence) -> pd.DataFrame:
    """Every combination of the given coordinates, as a long table."""
    index = pd.MultiIndex.from_product(list(axes.values()), names=list(axes))
    return index.to_frame(index=False)


# ---------------------------------------------------------------------------
# Generators.
# ---------------------------------------------------------------------------


def case_control(n_per_group: int = 30, effect: float = 10.0, seed: int = 0) -> Study:
    """
    Case-control study: patients and controls, one score each. `compare("score", by="group")` is an
    independent-samples comparison.

    Units: `subject` (`2 * n_per_group`). Variables at `subject`: `group` (control / patient), `age`
    (years), `sex` (F / M), `score` (points, SD 10 within each group).

    Planted:

    - `score`, patient - control: mean difference `effect` (default 10 points, Cohen's d = 1);
    - `age`, patient - control: 0 (null).

    Parameters
    ----------
    n_per_group: int, optional
        Subjects per group (at least 2).

    effect: float, optional
        Patients' mean score minus controls'.

    seed: int, optional

    Returns
    -------
    Study
    """
    n = _check_int("n_per_group", n_per_group, 2)
    effect = _check_float("effect", effect)
    rng = np.random.default_rng(seed)

    group = np.repeat(["control", "patient"], n)
    subjects = pd.DataFrame(
        {
            "subject": _ids("s", 2 * n),
            "group": group,
            "age": rng.integers(25, 66, size=2 * n),
            "sex": rng.choice(["F", "M"], size=2 * n),
        }
    )
    score = 50.0 + effect * (group == "patient") + rng.normal(0.0, 10.0, size=2 * n)

    study = _study(
        "Toy case-control study",
        "Patients and controls with one score each; patients score higher.",
        "case_control",
        {"n_per_group": n, "effect": effect, "seed": seed},
        [
            _planted("score", "group", ["patient", "control"], effect),
            _planted("age", "group", ["patient", "control"], 0.0),
        ],
    )
    v = study.variables
    study.units.add_level("subject", description="Participant")
    v.define("group", "subject", "category", categories=("control", "patient"), scale="nominal")
    v.define("age", "subject", "int", scale="ratio", measurement_unit="years", range=(18, 100))
    v.define("sex", "subject", "category", categories=("F", "M"), scale="nominal")
    v.define(
        "score",
        "subject",
        scale="interval",
        measurement_unit="points",
        description="Symptom score",
        origin="raw",
    )
    study.add_units("subject", subjects)
    study.add("score", pd.DataFrame({"subject": subjects["subject"], "score": score}))
    return study


def crossover(n_subjects: int = 24, effect: float = 5.0, seed: int = 0) -> Study:
    """
    Crossover trial: every subject is measured under placebo and drug. `condition` is a dimension, so
    `compare("score", by="condition")` is paired. Subjects differ much more from each other (SD 15) than
    their two measurements do (SD 3 each), so pairing matters: an independent comparison would miss the
    effect.

    Units: `subject`. Variables: `sequence` (AB / BA, balanced) at `subject`; `score` (points) and
    `heart_rate` (bpm), both with dimension `condition` (placebo, drug).

    Planted:

    - `score`, drug - placebo: mean difference `effect` (default 5 points; d_z about 1.2);
    - `heart_rate`, drug - placebo: 0 (null).

    Parameters
    ----------
    n_subjects: int, optional
        At least 2.

    effect: float, optional

    seed: int, optional

    Returns
    -------
    Study
    """
    n = _check_int("n_subjects", n_subjects, 2)
    effect = _check_float("effect", effect)
    rng = np.random.default_rng(seed)

    ids = _ids("s", n)
    conditions = ["placebo", "drug"]
    long = _grid(subject=ids, condition=conditions)
    drug = (long["condition"] == "drug").to_numpy()
    subject_score = np.repeat(rng.normal(100.0, 15.0, size=n), 2)
    subject_rate = np.repeat(rng.normal(70.0, 8.0, size=n), 2)
    long["score"] = subject_score + effect * drug + rng.normal(0.0, 3.0, size=2 * n)
    long["heart_rate"] = subject_rate + rng.normal(0.0, 4.0, size=2 * n)

    study = _study(
        "Toy crossover trial",
        "Every subject is measured under placebo and drug; the drug raises the score.",
        "crossover",
        {"n_subjects": n, "effect": effect, "seed": seed},
        [
            _planted("score", "condition", ["drug", "placebo"], effect),
            _planted("heart_rate", "condition", ["drug", "placebo"], 0.0),
        ],
    )
    v = study.variables
    study.units.add_level("subject", description="Participant")
    v.define(
        "sequence",
        "subject",
        "category",
        categories=("AB", "BA"),
        scale="nominal",
        kind="manipulated",
        description="Order of the conditions",
    )
    condition = Dim("condition", description="Treatment period")
    v.define("score", "subject", dims=[condition], scale="interval", measurement_unit="points")
    v.define("heart_rate", "subject", dims=[condition], scale="ratio", measurement_unit="bpm")
    study.add_units("subject", pd.DataFrame({"subject": ids, "sequence": np.resize(["AB", "BA"], n)}))
    study.add("score", long[["subject", "condition", "score"]])
    study.add("heart_rate", long[["subject", "condition", "heart_rate"]])
    return study


def longitudinal(
    n_per_group: int = 15,
    n_visits: int = 7,
    slope: float = -1.0,
    onset: float = 4.0,
    missing: float = 0.1,
    seed: int = 0,
) -> Study:
    """
    Longitudinal study, two groups: body weight at visits every 2 weeks. Treated subjects start losing
    weight after week `onset`; controls stay stable. Some visits are missing, so subjects have different
    weeks (ragged). Curves: `compare_along("weight", by="group", along="week")`; slopes:
    `compare("weight", by="group", reduce={"week": "slope"})`. Both are independent comparisons.

    Units: `subject`. Variables: `group` (control / treated) at `subject`; `weight` (kg) with dimension
    `week` (0, 2, ..., `2 * (n_visits - 1)`). Baseline weight SD 5 kg, visit noise SD 1 kg.

    Planted:

    - `weight`, treated - control, along `week`: `slope * max(week - onset, 0)` (default: 0 until week 4,
      then -2 kg per visit);
    - `weight` reduced to its slope over weeks, treated - control: the least-squares slope of that curve
      over the full visit schedule (default -0.857 kg/week);
    - `weight` at week 0, treated - control: 0 (null).

    Parameters
    ----------
    n_per_group: int, optional
        At least 2.

    n_visits: int, optional
        Visits per subject, every 2 weeks from week 0 (at least 2).

    slope: float, optional
        Weekly weight change of the treated group after `onset` (kg/week).

    onset: float, optional
        Week the treatment effect starts.

    missing: float, optional
        Probability that a visit after week 0 is missing.

    seed: int, optional

    Returns
    -------
    Study
    """
    n = _check_int("n_per_group", n_per_group, 2)
    n_visits = _check_int("n_visits", n_visits, 2)
    slope = _check_float("slope", slope)
    onset = _check_float("onset", onset, 0.0)
    missing = _check_float("missing", missing, 0.0, 0.9)
    rng = np.random.default_rng(seed)

    ids = _ids("s", 2 * n)
    group = np.repeat(["control", "treated"], n)
    weeks = np.arange(n_visits) * 2
    effect_curve = slope * np.maximum(weeks - onset, 0.0) + 0.0  # + 0.0 turns -0.0 into 0.0
    slope_effect = float(np.polyfit(weeks, effect_curve, 1)[0])

    long = _grid(subject=ids, week=weeks)
    treated = np.repeat(group == "treated", n_visits)
    week = long["week"].to_numpy()
    baseline = np.repeat(rng.normal(80.0, 5.0, size=2 * n), n_visits)
    own_slope = np.repeat(rng.normal(0.0, 0.1, size=2 * n), n_visits)
    long["weight"] = (
        baseline
        + own_slope * week
        + treated * slope * np.maximum(week - onset, 0.0)
        + rng.normal(0.0, 1.0, size=len(long))
    )
    keep = (week == 0) | (rng.random(len(long)) >= missing)
    long = long[keep]

    study = _study(
        "Toy longitudinal study",
        "Two groups weighed every 2 weeks; the treated group loses weight after the first weeks.",
        "longitudinal",
        {
            "n_per_group": n,
            "n_visits": n_visits,
            "slope": slope,
            "onset": onset,
            "missing": missing,
            "seed": seed,
        },
        [
            _planted(
                "weight",
                "group",
                ["treated", "control"],
                effect_curve,
                along="week",
                coordinates=[int(w) for w in weeks],
            ),
            _planted("weight", "group", ["treated", "control"], slope_effect, reduce={"week": "slope"}),
            _planted("weight", "group", ["treated", "control"], 0.0, subset={"week": 0}),
        ],
    )
    v = study.variables
    study.units.add_level("subject", description="Participant")
    v.define("group", "subject", "category", categories=("control", "treated"), scale="nominal")
    v.define(
        "weight",
        "subject",
        dims=[Dim("week", measurement_unit="week", description="Weeks since inclusion")],
        scale="ratio",
        measurement_unit="kg",
        range=(20, 300),
    )
    study.add_units("subject", pd.DataFrame({"subject": ids, "group": group}))
    study.add("weight", long)
    return study


def simulation_benchmark(
    n_regions: int = 12,
    n_runs: int = 5,
    snrs: Sequence[float] = (0, 5, 10, 20),
    n_boot: int = 100,
    effect: float = 0.03,
    seed: int = 0,
) -> Study:
    """
    Simulation benchmark: three methods (`wcset`, `a`, `b`) recover sources in several brain regions, with
    repeated simulation runs per region, at several noise levels. Runs are repetitions (a unit level), so
    `compare("accuracy", by="method", reduce={"run": "mean"}, subset={"snr": 10})` is paired across
    regions. Each run's accuracy also comes with upstream bootstrap draws (`accuracy_boot`).

    Units: `region > run`. Variables at `run`: `accuracy` (proportion correct) with dimensions `method`
    and `snr` (dB); `accuracy_boot`, its bootstrap draws (`replicates_of="accuracy"`, extra dimension
    `draw` of kind `"replicate"`), as if each run's 200 test items were resampled.

    Planted (after averaging runs, at every SNR):

    - `accuracy`, wcset - a: mean difference `effect` (default 0.03);
    - `accuracy`, wcset - b: 0 (null).

    Parameters
    ----------
    n_regions: int, optional
        At least 2.

    n_runs: int, optional
        Runs per region (at least 1).

    snrs: sequence of float, optional
        Signal-to-noise ratios (dB), at least one. Accuracy rises with SNR, from 0.5 to 0.8 for `a`.

    n_boot: int, optional
        Bootstrap draws per run, method and SNR (at least 2).

    effect: float, optional
        How much more accurate `wcset` is than `a`.

    seed: int, optional

    Returns
    -------
    Study
    """
    n_regions = _check_int("n_regions", n_regions, 2)
    n_runs = _check_int("n_runs", n_runs, 1)
    n_boot = _check_int("n_boot", n_boot, 2)
    effect = _check_float("effect", effect, -0.2, 0.2)
    snrs = [float(s) for s in snrs]
    if not snrs or len(set(snrs)) != len(snrs) or not all(np.isfinite(snrs)):
        raise ValueError(f"`snrs` must be distinct finite numbers, at least one; got {snrs}.")
    rng = np.random.default_rng(seed)
    methods = ["wcset", "a", "b"]
    n_items = 200

    regions = _ids("r", n_regions)
    runs = _ids("run", n_runs)
    long = _grid(region=regions, run=runs, method=methods, snr=snrs)
    snr = long["snr"].to_numpy()
    snr_span = max(snrs) - min(snrs) or 1.0
    base = 0.5 + 0.3 * (snr - min(snrs)) / snr_span  # 0.5 to 0.8: far enough from 1 to not clip
    region_index = long["region"].map({r: i for i, r in enumerate(regions)}).to_numpy()
    method_index = long["method"].map({m: i for i, m in enumerate(methods)}).to_numpy()
    difficulty = rng.normal(0.0, 0.05, size=n_regions)[region_index]
    region_method = rng.normal(0.0, 0.01, size=(n_regions, len(methods)))[region_index, method_index]
    shift = np.where(long["method"].to_numpy() == "a", 0.0, effect)
    accuracy = base + difficulty + region_method + shift + rng.normal(0.0, 0.02, size=len(long))
    long["accuracy"] = np.clip(accuracy, 0.0, 1.0)

    draws = rng.binomial(n_items, long["accuracy"].to_numpy()[:, None], size=(len(long), n_boot)) / n_items
    boot = long.loc[long.index.repeat(n_boot), ["region", "run", "method", "snr"]].reset_index(drop=True)
    boot["draw"] = np.tile(np.arange(n_boot), len(long))
    boot["accuracy_boot"] = draws.ravel()

    study = _study(
        "Toy simulation benchmark",
        "Three source-recovery methods over brain regions, repeated runs and noise levels.",
        "simulation_benchmark",
        {
            "n_regions": n_regions,
            "n_runs": n_runs,
            "snrs": snrs,
            "n_boot": n_boot,
            "effect": effect,
            "seed": seed,
        },
        [
            _planted("accuracy", "method", ["wcset", "a"], effect, reduce={"run": "mean"}, subset={"snr": s})
            for s in snrs
        ]
        + [
            _planted("accuracy", "method", ["wcset", "b"], 0.0, reduce={"run": "mean"}, subset={"snr": s})
            for s in snrs
        ],
    )
    study.units.add_level("region", description="Simulated source region")
    study.units.add_level("run", parents="region", description="Simulation run (repetition)")
    dims = [Dim("method"), Dim("snr", measurement_unit="dB", description="Signal-to-noise ratio")]
    v = study.variables
    v.define("accuracy", "run", dims=dims, scale="ratio", measurement_unit="proportion", range=(0, 1))
    v.define(
        "accuracy_boot",
        "run",
        dims=[*dims, Dim("draw", kind="replicate", description="Bootstrap draw over test items")],
        scale="ratio",
        measurement_unit="proportion",
        range=(0, 1),
        replicates_of="accuracy",
    )
    study.add_units("region", regions)
    study.add_units("run", long[["region", "run"]].drop_duplicates())
    study.add("accuracy", long)
    study.add("accuracy_boot", boot)
    return study


def timepoint_pairing(
    n_subjects: int = 3,
    n_times: int = 500,
    effect: float = 0.05,
    rho: float = 0.9,
    seed: int = 0,
) -> Study:
    """
    Timepoint pairing within one recording: two methods track a signal over time, scored by their
    correlation with the truth at every time sample. Within one subject, the time samples are the paired
    observations (`compare("correlation", by="method", subset={"subject": "s01"}, unit="time")`). The
    noise is autocorrelated (AR(1), coefficient `rho`), so consecutive samples are not independent and
    the effective sample size is far below `n_times`.

    Units: `subject`. Variable: `correlation` with dimensions `method` (standard, improved, matched) and
    `time` (s, sampled at 100 Hz).

    Planted, in every subject:

    - `correlation`, improved - standard, paired on time: mean difference `effect` (default 0.05);
    - `correlation`, matched - standard, paired on time: 0 (null);
    - serial correlation `rho` of each method's noise (noted in the entries);
    - `correlation`, improved - standard, over subjects after averaging time: `effect` (few subjects).

    Parameters
    ----------
    n_subjects: int, optional
        At least 1.

    n_times: int, optional
        Time samples (at least 10).

    effect: float, optional

    rho: float, optional
        AR(1) coefficient of the noise, in [0, 0.99].

    seed: int, optional

    Returns
    -------
    Study
    """
    n = _check_int("n_subjects", n_subjects, 1)
    n_times = _check_int("n_times", n_times, 10)
    effect = _check_float("effect", effect, -0.5, 0.5)
    rho = _check_float("rho", rho, 0.0, 0.99)
    rng = np.random.default_rng(seed)

    ids = _ids("s", n)
    methods = ["standard", "improved", "matched"]
    times = np.round(np.arange(n_times) / 100.0, 2)
    innovations = rng.normal(0.0, 0.05 * np.sqrt(1 - rho**2), size=(n, len(methods), n_times))
    noise = np.empty_like(innovations)
    noise[..., 0] = innovations[..., 0] / np.sqrt(1 - rho**2)
    for t in range(1, n_times):
        noise[..., t] = rho * noise[..., t - 1] + innovations[..., t]
    phase = rng.uniform(0, 2 * np.pi, size=(n, 1, 1))
    level = 0.6 + 0.1 * np.sin(2 * np.pi * 0.2 * times[None, None, :] + phase)
    values = level + np.array([0.0, effect, 0.0])[None, :, None] + noise
    long = _grid(subject=ids, method=methods, time=times)
    long["correlation"] = np.clip(values, -1.0, 1.0).ravel()

    planted = [
        _planted(
            "correlation",
            "method",
            [other, "standard"],
            value,
            subset={"subject": s},
            unit="time",
            note=f"noise is AR(1) with coefficient {rho}",
        )
        for s in ids
        for other, value in (("improved", effect), ("matched", 0.0))
    ]
    planted.append(
        _planted("correlation", "method", ["improved", "standard"], effect, reduce={"time": "mean"})
    )
    study = _study(
        "Toy timepoint pairing",
        "Three methods scored at every time sample of one recording per subject; autocorrelated noise.",
        "timepoint_pairing",
        {"n_subjects": n, "n_times": n_times, "effect": effect, "rho": rho, "seed": seed},
        planted,
    )
    study.units.add_level("subject", description="Recording")
    study.variables.define(
        "correlation",
        "subject",
        dims=[Dim("method"), Dim("time", measurement_unit="s")],
        scale="interval",
        range=(-1, 1),
        description="Correlation of the estimate with the true signal",
    )
    study.add_units("subject", ids)
    study.add("correlation", long)
    return study


def repeated_trials(
    n_per_group: int = 12,
    n_trials: int = 30,
    effect: float = 3.0,
    seed: int = 0,
) -> Study:
    """
    Repeated trials (an ERP study): two groups, many trials per subject, a voltage curve per trial. Trials
    are repetitions (a unit level) to average: `compare_along("erp", by="group", along="time",
    reduce={"trial": "mean"})` compares the evoked responses of independent groups.

    Units: `subject > trial`. Variables: `group` (control / patient) at `subject`; `erp` (µV) at `trial`
    with dimension `time` (ms, -100 to 500 every 10 ms). Every subject shows a component peaking at
    300 ms (amplitude 5 µV, SD 1 µV across subjects); single trials add white noise (SD 5 µV).

    Planted:

    - `erp`, patient - control, along `time`: `effect * exp(-(time - 300)² / (2 * 50²))` µV (default peak
      3 µV; above half of it between 241 and 359 ms);
    - `erp` averaged over the pre-stimulus window (time < 0), patient - control: 0 (null).

    Parameters
    ----------
    n_per_group: int, optional
        Subjects per group (at least 2).

    n_trials: int, optional
        Trials per subject (at least 1).

    effect: float, optional
        Extra component amplitude of patients (µV).

    seed: int, optional

    Returns
    -------
    Study
    """
    n = _check_int("n_per_group", n_per_group, 2)
    n_trials = _check_int("n_trials", n_trials, 1)
    effect = _check_float("effect", effect)
    rng = np.random.default_rng(seed)

    ids = _ids("s", 2 * n)
    group = np.repeat(["control", "patient"], n)
    times = np.arange(-100, 501, 10)
    shape = np.exp(-((times - 300.0) ** 2) / (2 * 50.0**2))
    amplitude = 5.0 + effect * (group == "patient") + rng.normal(0.0, 1.0, size=2 * n)
    erp = amplitude[:, None, None] * shape[None, None, :] + rng.normal(
        0.0, 5.0, size=(2 * n, n_trials, len(times))
    )
    long = _grid(subject=ids, trial=range(1, n_trials + 1), time=times)
    long["erp"] = erp.ravel()

    study = _study(
        "Toy ERP study",
        "Two groups, many trials per subject; patients have a larger component around 300 ms.",
        "repeated_trials",
        {"n_per_group": n, "n_trials": n_trials, "effect": effect, "seed": seed},
        [
            _planted(
                "erp",
                "group",
                ["patient", "control"],
                effect * shape,
                reduce={"trial": "mean"},
                along="time",
                coordinates=[int(t) for t in times],
            ),
            _planted(
                "erp",
                "group",
                ["patient", "control"],
                0.0,
                subset={"time": [int(t) for t in times if t < 0]},
                reduce={"time": "mean", "trial": "mean"},
            ),
        ],
    )
    study.units.add_level("subject", description="Participant")
    study.units.add_level("trial", parents="subject", description="Stimulus presentation")
    v = study.variables
    v.define("group", "subject", "category", categories=("control", "patient"), scale="nominal")
    v.define(
        "erp",
        "trial",
        dims=[Dim("time", measurement_unit="ms", description="Time from stimulus onset")],
        scale="interval",
        measurement_unit="µV",
        description="Event-related potential at one electrode",
    )
    study.add_units("subject", pd.DataFrame({"subject": ids, "group": group}))
    study.add_units("trial", long[["subject", "trial"]].drop_duplicates())
    study.add("erp", long)
    return study


def crossed(
    n_subjects: int = 20,
    n_stimuli: int = 16,
    n_repeats: int = 2,
    effect: float = 30.0,
    seed: int = 0,
) -> Study:
    """
    Crossed subjects x stimuli: every subject sees every stimulus `n_repeats` times; half the stimuli are
    incongruent. A trial belongs to one subject *and* one stimulus (`trial < subject * stimulus`), and the
    condition lives on the stimulus. `compare("rt", by="condition", reduce={"trial": "mean"},
    unit="subject")` is paired across subjects.

    Units: `subject`, `stimulus`, `trial < subject * stimulus`. Variables: `condition` (congruent /
    incongruent) at `stimulus`; `rt` (ms) and `correct` (bool) at `trial`. Response times: 500 ms, SD 50
    across subjects, SD 20 across stimuli, SD 80 across trials. Stimuli are a sample too: with 16 of
    them, the observed effect varies around `effect` with the stimuli drawn (SD about 10 ms), a variance
    that a by-subject comparison does not see.

    Planted (trials averaged per subject and condition):

    - `rt`, incongruent - congruent: mean difference `effect` (default 30 ms);
    - `correct`, incongruent - congruent: 0 (null; 95% correct in both).

    Parameters
    ----------
    n_subjects: int, optional
        At least 2.

    n_stimuli: int, optional
        Even, at least 2 (half per condition).

    n_repeats: int, optional
        Presentations of each stimulus to each subject (at least 1).

    effect: float, optional
        Slowing on incongruent stimuli (ms).

    seed: int, optional

    Returns
    -------
    Study
    """
    n_subjects = _check_int("n_subjects", n_subjects, 2)
    n_stimuli = _check_int("n_stimuli", n_stimuli, 2)
    if n_stimuli % 2:
        raise ValueError(f"`n_stimuli` must be even (half congruent, half incongruent), got {n_stimuli}.")
    n_repeats = _check_int("n_repeats", n_repeats, 1)
    effect = _check_float("effect", effect)
    rng = np.random.default_rng(seed)

    subjects = _ids("s", n_subjects)
    stimuli = _ids("x", n_stimuli)
    condition = np.resize(["congruent", "incongruent"], n_stimuli)
    long = _grid(subject=subjects, stimulus=stimuli, trial=range(1, n_repeats + 1))
    subject_index = np.repeat(np.arange(n_subjects), n_stimuli * n_repeats)
    stimulus_index = np.tile(np.repeat(np.arange(n_stimuli), n_repeats), n_subjects)
    incongruent = condition[stimulus_index] == "incongruent"
    rt = (
        500.0
        + rng.normal(0.0, 50.0, size=n_subjects)[subject_index]
        + rng.normal(0.0, 20.0, size=n_stimuli)[stimulus_index]
        + effect * incongruent
        + rng.normal(0.0, 80.0, size=len(long))
    )
    long["rt"] = np.maximum(rt, 150.0)
    long["correct"] = rng.random(len(long)) < 0.95

    study = _study(
        "Toy crossed design",
        "Every subject sees every stimulus; incongruent stimuli slow responses down.",
        "crossed",
        {
            "n_subjects": n_subjects,
            "n_stimuli": n_stimuli,
            "n_repeats": n_repeats,
            "effect": effect,
            "seed": seed,
        },
        [
            _planted(
                "rt",
                "condition",
                ["incongruent", "congruent"],
                effect,
                reduce={"trial": "mean"},
                unit="subject",
            ),
            _planted(
                "correct",
                "condition",
                ["incongruent", "congruent"],
                0.0,
                statistic="prop_diff",
                reduce={"trial": "mean"},
                unit="subject",
            ),
        ],
    )
    study.units.define("trial < subject * stimulus")
    v = study.variables
    v.define("condition", "stimulus", "category", categories=("congruent", "incongruent"), scale="nominal")
    v.define(
        "rt", "trial", scale="ratio", measurement_unit="ms", range=(0, None), description="Response time"
    )
    v.define("correct", "trial", "bool", scale="nominal", description="Correct response")
    study.add_units("subject", subjects)
    study.add_units("stimulus", pd.DataFrame({"stimulus": stimuli, "condition": condition}))
    study.add_units("trial", long[["subject", "stimulus", "trial"]])
    study.add("rt", long[["subject", "stimulus", "trial", "rt"]])
    study.add("correct", long[["subject", "stimulus", "trial", "correct"]])
    return study


def method_comparison(
    n_subjects: int = 16,
    n_sources: int = 200,
    n_missing: int = 5,
    n_depth_bins: int = 5,
    effect: float = 0.05,
    seed: int = 0,
) -> Study:
    """
    Method comparison against a reference, per source: three methods (`proposed`, `alternative`,
    `baseline`) are scored by their error at every source of every subject, for three sensor types. Every
    factor is a dimension, so every comparison is paired; sources differ in number and identity between
    subjects (ragged); `alternative` failed in `n_missing` subjects and has no values there. Lower error
    is better. Shaped like the mindmap-bem manuscript (TODO.md).

    `compare("error", by="method", reference="proposed", subset={"sensors": "eeg"},
    reduce={"source": "median"}, higher_is_better=False)` compares per-subject median errors, each pair on
    its complete cases.

    Units: `subject`. Variables at `subject`:

    - `error` (dims `method`, `sensors`, `source`): error per source, positive, rising with depth;
    - `bias` (same dims): a signed per-source error, centred on 0 for every method;
    - `depth` (dim `source`, mm): each source's distance to the inner skull;
    - `error_depth` (dims `method`, `sensors`, `depth_bin`): median `error` per depth bin (bin centres in
      mm), as a pipeline would store it;
    - `accepted` (dim `method`, bool): False where `alternative` failed.

    Planted (on per-subject medians over sources; the differences hold in every depth bin too):

    - `error`, proposed - baseline: `-effect` for `eeg` and `mag` (default -0.05), 0 for `grad` (null);
    - `error`, alternative - proposed: `2 * effect`, on `n_subjects - n_missing` subjects;
    - `bias`, proposed - baseline: 0 for every sensor type (null).

    Parameters
    ----------
    n_subjects: int, optional
        At least 3.

    n_sources: int, optional
        Typical sources per subject (each subject has ±10%, drawn from its own set of ids); at least 10.

    n_missing: int, optional
        Subjects where `alternative` failed (0 to `n_subjects - 2`).

    n_depth_bins: int, optional
        Bins of `error_depth` (at least 1).

    effect: float, optional
        How much lower `proposed`'s error is than `baseline`'s, for EEG and magnetometers.

    seed: int, optional

    Returns
    -------
    Study
    """
    n_subjects = _check_int("n_subjects", n_subjects, 3)
    n_sources = _check_int("n_sources", n_sources, 10)
    n_missing = _check_int("n_missing", n_missing, 0)
    if n_missing > n_subjects - 2:
        raise ValueError(f"`n_missing` must be at most n_subjects - 2 = {n_subjects - 2}, got {n_missing}.")
    n_depth_bins = _check_int("n_depth_bins", n_depth_bins, 1)
    effect = _check_float("effect", effect, 0.0, 0.1)
    rng = np.random.default_rng(seed)

    subjects = _ids("s", n_subjects)
    methods = ["proposed", "alternative", "baseline"]
    sensors = ["eeg", "mag", "grad"]
    base = {("baseline", s): 0.20 for s in sensors} | {
        ("proposed", s): 0.20 - (effect if s != "grad" else 0.0) for s in sensors
    }
    base |= {("alternative", s): base[("proposed", s)] + 2 * effect for s in sensors}
    failed = set(rng.choice(subjects, size=n_missing, replace=False).tolist())
    max_depth = 50.0
    edges = np.linspace(0.0, max_depth, n_depth_bins + 1)
    centres = np.round((edges[:-1] + edges[1:]) / 2, 1)

    error_parts, bias_parts, depth_parts, binned_parts = [], [], [], []
    for subject in subjects:
        n_src = int(rng.integers(int(0.9 * n_sources), int(1.1 * n_sources) + 1))
        sources = np.sort(rng.choice(int(1.5 * n_sources), size=n_src, replace=False))
        depth = rng.uniform(0.0, max_depth, size=n_src)
        depth_parts.append(pd.DataFrame({"subject": subject, "source": sources, "depth": depth}))
        bins = np.clip(np.digitize(depth, edges[1:-1]), 0, n_depth_bins - 1)
        offset = rng.normal(0.0, 0.01)
        for method in methods:
            if method == "alternative" and subject in failed:
                continue
            for sensor in sensors:
                shift = rng.normal(0.0, 0.01)
                error = base[(method, sensor)] + offset + shift + 0.002 * depth + rng.normal(0.0, 0.03, n_src)
                error = np.maximum(error, 0.0)
                bias = rng.normal(0.0, 0.05, n_src)
                part = {"subject": subject, "method": method, "sensors": sensor, "source": sources}
                error_parts.append(pd.DataFrame({**part, "error": error}))
                bias_parts.append(pd.DataFrame({**part, "bias": bias}))
                medians = pd.Series(error).groupby(bins).median().reindex(range(n_depth_bins))
                binned_parts.append(
                    pd.DataFrame(
                        {
                            "subject": subject,
                            "method": method,
                            "sensors": sensor,
                            "depth_bin": centres,
                            "error_depth": medians.to_numpy(),
                        }
                    )
                )
    accepted = _grid(subject=subjects, method=methods)
    accepted["accepted"] = ~((accepted["method"] == "alternative") & accepted["subject"].isin(failed))

    complete = n_subjects - n_missing
    planted = [
        _planted(
            "error",
            "method",
            ["proposed", "baseline"],
            -effect if s != "grad" else 0.0,
            subset={"sensors": s},
            reduce={"source": "median"},
            n=n_subjects,
            note="lower is better",
        )
        for s in sensors
    ]
    planted += [
        _planted(
            "error",
            "method",
            ["alternative", "proposed"],
            2 * effect,
            subset={"sensors": s},
            reduce={"source": "median"},
            n=complete,
            note="lower is better",
        )
        for s in sensors
    ]
    planted += [
        _planted(
            "bias",
            "method",
            ["proposed", "baseline"],
            0.0,
            subset={"sensors": s},
            reduce={"source": "median"},
            n=n_subjects,
        )
        for s in sensors
    ]
    study = _study(
        "Toy method comparison",
        "Three methods scored per source against a reference, for three sensor types; one method failed "
        "in some subjects. Lower error is better.",
        "method_comparison",
        {
            "n_subjects": n_subjects,
            "n_sources": n_sources,
            "n_missing": n_missing,
            "n_depth_bins": n_depth_bins,
            "effect": effect,
            "seed": seed,
        },
        planted,
    )
    study.units.add_level("subject", description="Participant")
    method, sensor = Dim("method", description="Method compared to the reference"), Dim("sensors")
    source = Dim("source", description="Source id (each subject has its own source space)")
    v = study.variables
    v.define(
        "error", "subject", dims=[method, sensor, source], scale="ratio", range=(0, None), origin="derived"
    )
    v.define("bias", "subject", dims=[method, sensor, source], scale="interval", origin="derived")
    v.define("depth", "subject", dims=[source], scale="ratio", measurement_unit="mm", range=(0, None))
    v.define(
        "error_depth",
        "subject",
        dims=[method, sensor, Dim("depth_bin", measurement_unit="mm", description="Centre of the depth bin")],
        scale="ratio",
        range=(0, None),
        origin="derived",
        description="Median error per depth bin",
    )
    v.define("accepted", "subject", "bool", dims=[method], scale="nominal", description="Method succeeded")
    study.add_units("subject", subjects)
    study.add("error", pd.concat(error_parts, ignore_index=True))
    study.add("bias", pd.concat(bias_parts, ignore_index=True))
    study.add("depth", pd.concat(depth_parts, ignore_index=True))
    study.add("error_depth", pd.concat(binned_parts, ignore_index=True))
    study.add("accepted", accepted)
    return study
