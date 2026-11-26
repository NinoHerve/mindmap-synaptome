import time

import numpy as np
import pandas as pd
import pytest

import synaptome as syn
from synaptome import datasets

GENERATORS = [
    datasets.case_control,
    datasets.crossover,
    datasets.longitudinal,
    datasets.simulation_benchmark,
    datasets.timepoint_pairing,
    datasets.repeated_trials,
    datasets.crossed,
    datasets.method_comparison,
]
ids = [g.__name__ for g in GENERATORS]


def frames(study):
    return {name: study.to_df(name) for name in study.variables}


def planted(study, **match):
    entries = study.info.extra["planted"]
    return [e for e in entries if all(e.get(k) == v for k, v in match.items())]


# -- Every generator --------------------------------------------------------------------------


def test_every_generator_is_exported():
    assert sorted(datasets.__all__) == sorted(ids)
    assert syn.datasets is datasets


@pytest.mark.parametrize("generator", GENERATORS, ids=ids)
def test_deterministic_for_a_seed(generator):
    a, b, c = generator(seed=3), generator(seed=3), generator(seed=4)
    fa, fb, fc = frames(a), frames(b), frames(c)
    for name in fa:
        pd.testing.assert_frame_equal(fa[name], fb[name])
    assert a.info.extra == b.info.extra
    assert any(not fa[n].equals(fc[n]) for n in fa)
    assert a.info.extra["generator"]["parameters"]["seed"] == 3


@pytest.mark.parametrize("generator", GENERATORS, ids=ids)
def test_fully_defined_and_planted_entries_are_consistent(generator):
    study = generator()  # warnings are errors: no InferenceNotice may fire
    assert study.info.title.startswith("Toy ")
    assert study.info.description
    for name in study.variables:
        var = study.variables[name]
        assert not var.inferred
        assert var.scale is not None
        assert study.n_values(name) > 0

    entries = study.info.extra["planted"]
    assert any(e["value"] == 0.0 for e in entries), "every toy study plants a null effect"
    assert any(np.any(np.asarray(e["value"]) != 0) for e in entries), "and a real one"
    for e in entries:
        var = study.variables[e["outcome"]]
        df = study.to_df(e["outcome"])
        in_dims = e["by"] in var.dim_names
        groups = set(df[e["by"]]) if in_dims else set(study.variables[e["by"]].categories)
        assert set(e["contrast"]) <= groups
        for key in e.get("subset", {}):
            assert key in df.columns
        if "along" in e:
            assert e["along"] in var.dim_names
            assert sorted(set(df[e["along"]])) == e["coordinates"]
            assert len(e["value"]) == len(e["coordinates"])


@pytest.mark.parametrize("generator", GENERATORS, ids=ids)
def test_save_load_round_trip(generator, tmp_path):
    study = generator()
    study.save(tmp_path / "toy.syn")
    loaded = syn.load(tmp_path / "toy.syn")
    assert loaded.info.extra == study.info.extra
    before, after = frames(study), frames(loaded)
    assert before.keys() == after.keys()
    for name in before:
        pd.testing.assert_frame_equal(before[name], after[name], check_categorical=False)


# -- Planted effects, recovered with plain pandas on large samples ----------------------------


def test_case_control_effects():
    study = datasets.case_control(n_per_group=5000, effect=10.0, seed=1)
    df = study.to_df("score").merge(study.to_df("group")).merge(study.to_df("age"))
    means = df.groupby("group", observed=True)[["score", "age"]].mean()
    assert means.loc["patient", "score"] - means.loc["control", "score"] == pytest.approx(10.0, abs=1.0)
    assert means.loc["patient", "age"] - means.loc["control", "age"] == pytest.approx(0.0, abs=1.0)
    assert study.units.n_units("subject") == 10000


def test_crossover_effects_and_pairing():
    study = datasets.crossover(n_subjects=5000, effect=5.0, seed=1)
    score = study.to_df("score").pivot(index="subject", columns="condition", values="score")
    rate = study.to_df("heart_rate").pivot(index="subject", columns="condition", values="heart_rate")
    diff = score["drug"] - score["placebo"]
    assert diff.mean() == pytest.approx(5.0, abs=0.3)
    assert (rate["drug"] - rate["placebo"]).mean() == pytest.approx(0.0, abs=0.4)
    assert diff.std() < 0.5 * score["placebo"].std()  # within-subject spread far below between-subject
    sequence = study.to_df("sequence")["sequence"].value_counts()
    assert sequence["AB"] == sequence["BA"] == 2500


def test_longitudinal_curve_slope_and_baseline():
    study = datasets.longitudinal(n_per_group=2000, slope=-1.0, onset=4.0, missing=0.0, seed=1)
    df = study.to_df("weight").merge(study.to_df("group"))
    curve = df.groupby(["week", "group"], observed=True)["weight"].mean().unstack()
    observed = (curve["treated"] - curve["control"]).to_numpy()
    (along,) = planted(study, along="week")
    assert along["value"] == [0.0, 0.0, 0.0, -2.0, -4.0, -6.0, -8.0]
    np.testing.assert_allclose(observed, along["value"], atol=0.7)

    slopes = df.groupby(["subject", "group"], observed=True).apply(
        lambda g: np.polyfit(g["week"], g["weight"], 1)[0], include_groups=False
    )
    slopes = slopes.groupby(level="group", observed=True).mean()
    (slope_entry,) = planted(study, reduce={"week": "slope"})
    weeks = np.arange(7) * 2
    assert slope_entry["value"] == pytest.approx(np.polyfit(weeks, -np.maximum(weeks - 4, 0), 1)[0])
    assert slopes["treated"] - slopes["control"] == pytest.approx(slope_entry["value"], abs=0.02)


def test_longitudinal_is_ragged():
    study = datasets.longitudinal(n_per_group=50, missing=0.3, seed=2)
    visits = study.to_df("weight").groupby("subject")["week"].agg(["count", "min"])
    assert visits["count"].nunique() > 1
    assert (visits["min"] == 0).all()  # week 0 is never missing
    full = datasets.longitudinal(n_per_group=3, missing=0.0)
    assert full.n_values("weight") == 6 * 7


def test_simulation_benchmark_effects_and_replicates():
    study = datasets.simulation_benchmark(n_regions=2000, n_runs=2, n_boot=20, effect=0.03, seed=1)
    acc = study.to_df("accuracy")
    by_region = acc.groupby(["region", "method", "snr"])["accuracy"].mean().unstack("method")
    diffs = (by_region["wcset"] - by_region["a"]).groupby(level="snr").mean()
    nulls = (by_region["wcset"] - by_region["b"]).groupby(level="snr").mean()
    np.testing.assert_allclose(diffs, 0.03, atol=0.003)
    np.testing.assert_allclose(nulls, 0.0, atol=0.003)
    assert by_region.groupby(level="snr").mean()["a"].is_monotonic_increasing

    boot = study.to_df("accuracy_boot")
    boot_mean = boot.groupby(["region", "run", "method", "snr"])["accuracy_boot"].mean().rename("boot")
    joined = acc.set_index(["region", "run", "method", "snr"]).join(boot_mean)
    assert (joined["boot"] - joined["accuracy"]).abs().mean() < 0.01  # draws centred on the run's accuracy
    assert study.variables["accuracy_boot"].replicates_of == "accuracy"
    assert study.units.ids("run").shape[0] == 4000


def test_timepoint_pairing_effect_and_serial_correlation():
    study = datasets.timepoint_pairing(n_subjects=2, n_times=20000, effect=0.05, rho=0.9, seed=1)
    df = study.to_df("correlation").pivot(index=["subject", "time"], columns="method", values="correlation")
    diff = df["improved"] - df["standard"]
    for _, d in diff.groupby(level="subject"):
        assert d.mean() == pytest.approx(0.05, abs=0.01)
        d = d.to_numpy() - d.mean()
        assert np.corrcoef(d[:-1], d[1:])[0, 1] == pytest.approx(0.9, abs=0.02)
    null = (df["matched"] - df["standard"]).groupby(level="subject").mean()
    np.testing.assert_allclose(null, 0.0, atol=0.01)
    assert len(planted(study, unit="time")) == 4


def test_repeated_trials_component_and_null_window():
    study = datasets.repeated_trials(n_per_group=1000, n_trials=5, effect=2.0, seed=1)
    df = study.to_df("erp").merge(study.to_df("group"))
    evoked = df.groupby(["subject", "group", "time"], observed=True)["erp"].mean().reset_index()
    curve = evoked.groupby(["time", "group"], observed=True)["erp"].mean().unstack()
    (along,) = planted(study, along="time")
    np.testing.assert_allclose(curve["patient"] - curve["control"], along["value"], atol=0.5)
    assert max(along["value"]) == pytest.approx(2.0)
    pre = curve.loc[curve.index < 0]
    assert (pre["patient"] - pre["control"]).mean() == pytest.approx(0.0, abs=0.3)
    assert study.units.parents("trial") == ("subject",)


def test_crossed_effects_and_structure():
    study = datasets.crossed(n_subjects=1000, n_stimuli=400, n_repeats=1, effect=30.0, seed=1)
    df = study.to_df("rt").merge(study.to_df("correct")).merge(study.to_df("condition"))
    per_subject = df.groupby(["subject", "condition"], observed=True)[["rt", "correct"]].mean().unstack()
    rt_diff = (per_subject["rt"]["incongruent"] - per_subject["rt"]["congruent"]).mean()
    correct_diff = (per_subject["correct"]["incongruent"] - per_subject["correct"]["congruent"]).mean()
    assert rt_diff == pytest.approx(30.0, abs=8.0)
    assert correct_diff == pytest.approx(0.0, abs=0.01)
    assert study.units.parents("trial") == ("subject", "stimulus")
    small = datasets.crossed(n_subjects=3, n_stimuli=4, n_repeats=2)
    assert small.units.n_units("trial") == 3 * 4 * 2
    assert small.to_df("condition")["condition"].value_counts().tolist() == [2, 2]


def test_method_comparison_effects_and_complete_cases():
    study = datasets.method_comparison(n_subjects=400, n_sources=200, n_missing=100, effect=0.05, seed=1)
    medians = (
        study.to_df("error").groupby(["subject", "method", "sensors"])["error"].median().unstack("method")
    )
    bias = study.to_df("bias").groupby(["subject", "method", "sensors"])["bias"].median().unstack("method")
    for sensor, expected in {"eeg": -0.05, "mag": -0.05, "grad": 0.0}.items():
        m = medians.xs(sensor, level="sensors")
        assert (m["proposed"] - m["baseline"]).mean() == pytest.approx(expected, abs=0.004)
        pair = m[["alternative", "proposed"]].dropna()
        assert len(pair) == 300
        assert (pair["alternative"] - pair["proposed"]).mean() == pytest.approx(0.10, abs=0.004)
        b = bias.xs(sensor, level="sensors")
        assert (b["proposed"] - b["baseline"]).mean() == pytest.approx(0.0, abs=0.004)
        (entry,) = planted(
            study, outcome="error", contrast=["alternative", "proposed"], subset={"sensors": sensor}
        )
        assert entry["n"] == 300


def test_method_comparison_missing_method_and_validity():
    study = datasets.method_comparison(n_subjects=8, n_sources=20, n_missing=3, seed=2)
    error = study.to_df("error")
    with_alternative = set(error.loc[error["method"] == "alternative", "subject"])
    accepted = study.to_df("accepted")
    failed = set(accepted.loc[~accepted["accepted"], "subject"])
    assert len(failed) == 3
    assert with_alternative == set(study.units.ids("subject")["subject"]) - failed
    assert set(accepted.loc[~accepted["accepted"], "method"]) == {"alternative"}


def test_method_comparison_is_ragged_and_bins_are_medians():
    study = datasets.method_comparison(n_subjects=4, n_sources=100, n_missing=1, n_depth_bins=5, seed=3)
    depth = study.to_df("depth")
    per_subject = depth.groupby("subject")["source"].agg(["count", lambda s: frozenset(s)])
    assert per_subject["count"].nunique() > 1
    assert per_subject.iloc[:, 1].nunique() == 4  # every subject has its own source ids
    assert per_subject["count"].between(90, 110).all()

    error = study.to_df("error").merge(depth)
    edges = np.linspace(0, 50, 6)
    error["depth_bin"] = np.round((edges[:-1] + edges[1:]) / 2, 1)[np.digitize(error["depth"], edges[1:-1])]
    expected = (
        error.groupby(["subject", "method", "sensors", "depth_bin"])["error"].median().rename("expected")
    )
    stored = study.to_df("error_depth").set_index(["subject", "method", "sensors", "depth_bin"])
    joined = stored.join(expected)
    np.testing.assert_allclose(joined["error_depth"], joined["expected"])
    assert sorted(set(stored.index.get_level_values("depth_bin"))) == [5.0, 15.0, 25.0, 35.0, 45.0]


# -- Size parameters and errors ----------------------------------------------------------------


def test_size_parameters_are_respected():
    assert datasets.case_control(n_per_group=7).units.n_units("subject") == 14
    assert datasets.crossover(n_subjects=5).n_values("score") == 10
    assert datasets.longitudinal(n_per_group=2, n_visits=3, missing=0.0).n_values("weight") == 12
    bench = datasets.simulation_benchmark(n_regions=3, n_runs=2, snrs=(0, 10), n_boot=4)
    assert bench.n_values("accuracy") == 3 * 2 * 3 * 2
    assert bench.n_values("accuracy_boot") == 3 * 2 * 3 * 2 * 4
    assert datasets.timepoint_pairing(n_subjects=1, n_times=50).n_values("correlation") == 150
    assert datasets.repeated_trials(n_per_group=2, n_trials=3).n_values("erp") == 4 * 3 * 61
    assert datasets.method_comparison(n_subjects=3, n_sources=10, n_missing=0, n_depth_bins=2).n_values(
        "error_depth"
    ) == (3 * 3 * 3 * 2)


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (
            lambda: datasets.case_control(n_per_group=1),
            r"`n_per_group` must be an integer of at least 2, got 1",
        ),
        (lambda: datasets.crossover(n_subjects=2.5), r"`n_subjects` must be an integer"),
        (lambda: datasets.crossover(n_subjects=True), r"`n_subjects` must be an integer"),
        (lambda: datasets.case_control(effect="big"), r"`effect` must be a number"),
        (lambda: datasets.longitudinal(missing=0.95), r"`missing` must be a finite number in \[0.0, 0.9\]"),
        (lambda: datasets.longitudinal(slope=np.nan), r"`slope` must be a finite number"),
        (lambda: datasets.simulation_benchmark(snrs=()), r"`snrs` must be distinct finite numbers"),
        (lambda: datasets.simulation_benchmark(snrs=(5, 5)), r"`snrs` must be distinct"),
        (lambda: datasets.timepoint_pairing(rho=1.0), r"`rho` must be a finite number in \[0.0, 0.99\]"),
        (lambda: datasets.timepoint_pairing(n_times=5), r"`n_times` must be an integer of at least 10"),
        (lambda: datasets.crossed(n_stimuli=5), r"`n_stimuli` must be even"),
        (lambda: datasets.method_comparison(n_subjects=5, n_missing=4), r"`n_missing` must be at most"),
        (lambda: datasets.method_comparison(effect=0.5), r"`effect` must be a finite number in \[0.0, 0.1\]"),
    ],
)
def test_invalid_parameters_raise(call, match):
    with pytest.raises(ValueError, match=match):
        call()


def test_edge_sizes():
    one = datasets.timepoint_pairing(n_subjects=1, n_times=10)
    assert one.units.n_units("subject") == 1
    no_missing = datasets.method_comparison(n_subjects=3, n_sources=10, n_missing=0)
    assert no_missing.to_df("accepted")["accepted"].all()
    single_snr = datasets.simulation_benchmark(n_regions=2, n_runs=1, snrs=(10,), n_boot=2)
    assert len(planted(single_snr)) == 2


# -- Scale: the mindmap-bem manuscript's size ---------------------------------------------------


@pytest.mark.slow
def test_manuscript_size_stays_fast(tmp_path):
    start = time.perf_counter()
    study = datasets.method_comparison(n_sources=7000)
    assert sum(study.n_values(n) for n in study.variables) > 1_900_000
    reduced = study.to_df("error", reduce={"source": "median"})
    assert len(reduced) == (16 * 2 + 11) * 3
    study.save(tmp_path / "big.syn")
    loaded = syn.load(tmp_path / "big.syn", variables=["error"])
    assert loaded.n_values("error") == study.n_values("error")
    # about 3 s on a laptop (2026-11); the bound only catches a quadratic blow-up
    assert time.perf_counter() - start < 60
