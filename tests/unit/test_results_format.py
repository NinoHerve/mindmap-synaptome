import numpy as np
import pandas as pd
import pytest

import synaptome as syn
from synaptome import datasets
from synaptome.results.format import format_estimate, format_number, format_p, markdown_table

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")

M = "\u2212"  # minus sign


@pytest.mark.parametrize(
    ("p", "text"),
    [
        (0.0321, ".032"),
        (0.05, ".050"),
        (0.0004, "< .001"),
        (0.001, ".001"),
        (0.9994, "> .999"),
        (1.0, "> .999"),
        (0.12345, ".123"),
        (float("nan"), "—"),
        (None, "—"),
    ],
)
def test_apa_p_values(p, text):
    assert format_p(p) == text


@pytest.mark.parametrize(
    ("x", "digits", "text"),
    [
        (0.4249, 2, "0.42"),
        (-0.4251, 2, f"{M}0.43"),
        (-0.001, 2, "0.00"),  # no negative zero
        (12.0, 1, "12.0"),
        (3.14159, 0, "3"),
        (float("nan"), 2, "—"),
        (float("inf"), 2, "∞"),
        (-float("inf"), 2, f"{M}∞"),
    ],
)
def test_numbers(x, digits, text):
    assert format_number(x, digits) == text


def test_estimate_cells():
    assert format_estimate(0.4249, 0.1234, 0.7111) == "0.42 [0.12, 0.71]"
    assert format_estimate(-1.0, -2.5, 0.25, digits=1) == f"{M}1.0 [{M}2.5, 0.2]"
    assert format_estimate(0.5) == "0.50"
    assert format_estimate(0.5, float("nan"), float("nan")) == "0.50 [—, —]"


def test_markdown_table_shape_alignment_and_escaping():
    frame = pd.DataFrame({"Pair": ["a | b", "c"], "p": ["< .001", ".032"], "n": ["12", "—"]})
    lines = markdown_table(frame).split("\n")
    assert lines[0] == "| Pair | p | n |"
    assert lines[1] == "| :--- | ---: | ---: |"
    assert lines[2] == "| a \\| b | < .001 | 12 |"
    assert len(lines) == 4


@pytest.fixture(scope="module")
def welch():
    study = datasets.case_control(n_per_group=10)
    return study.compare("score", by="group", reference="patient").test("welch")


def test_pretty_pairwise_on_hand_checked_numbers(welch):
    row = welch.table.iloc[0]
    pretty = welch.to_frame(pretty=True)
    assert list(pretty.columns) == ["Pair", "t", "df", "p", "n", "Mean difference [95% CI]", "Hedges' g"]
    cells = pretty.iloc[0]
    assert cells["Pair"] == f"patient {M} control"
    assert cells["t"] == f"{row['statistic']:.2f}".replace("-", M)
    assert cells["df"] == f"{row['df']:.2f}"
    assert cells["p"] == format_p(row["p"])
    assert cells["n"] == "10 / 10"
    assert cells["Mean difference [95% CI]"] == (
        f"{row['mean_diff']:.2f} [{row['mean_diff_ci_low']:.2f}, {row['mean_diff_ci_high']:.2f}]".replace(
            "-", M
        )
    )
    assert welch.to_frame(pretty=True, digits=3).iloc[0]["Hedges' g"] == f"{row['hedges_g']:.3f}".replace(
        "-", M
    )


def test_raw_frames(welch):
    pd.testing.assert_frame_equal(welch.to_frame(), welch.table)
    pd.testing.assert_frame_equal(welch.to_frame(vs=True), welch.vs())
    with pytest.raises(ValueError, match="`digits` must be an integer from 0 to 10"):
        welch.to_frame(pretty=True, digits=-1)


def test_notes(welch):
    text = welch.to_markdown()
    assert text.endswith("*Note.* Welch's t-test, two-sided. Not pre-specified.")
    one_sided = welch.question.test("welch", alternative="greater", offset=2.5).to_markdown()
    assert f"Welch's t-test, one-sided (H1: a {M} b > 2.5)." in one_sided


def test_corrected_column_and_notes_with_several_pairs():
    study = datasets.method_comparison(n_subjects=8)
    q = study.compare(
        "error", by="method", reference="proposed", subset={"sensors": "eeg"}, reduce={"source": "median"}
    )
    r = q.test("wilcoxon", alternative="less")
    pretty = r.to_frame(pretty=True)
    assert "p (holm)" in pretty.columns
    assert "p values corrected with Holm across 2 comparisons." in r.to_markdown()
    assert "p (holm)" not in r.correct("none").to_frame(pretty=True).columns
    pooled = syn.correct([r, q.test("paired_ttest")], "holm")[0]
    assert "across 4 comparisons of 2 results" in pooled.to_markdown()


def test_vs_tables_show_the_oriented_hypothesis():
    study = datasets.crossover(n_subjects=10)
    q = study.compare("score", by="condition", reference="drug", higher_is_better=False)
    r = q.test("wilcoxon", alternative="less")
    pretty = r.to_frame(pretty=True, vs=True)
    assert list(pretty.columns[:3]) == ["Reference", "Competitor", "H1"]
    assert pretty.iloc[0]["H1"] == "> 0.00"  # lower is better: "less" reads as "reference better"
    assert "W" not in pretty.columns  # the statistic doesn't reorient
    assert "(lower is better)" in r.to_markdown(vs=True)


def test_bootstrap_and_independence_notes():
    q = datasets.crossover(n_subjects=10).compare("score", by="condition")
    text = q.test("bootstrap", n_boot=50, interval="percentile").to_markdown()
    assert "Bootstrap test of Mean difference (50 draws, seed 0, percentile interval), two-sided." in text
    assert "Mean difference [95% CI]" in text
    tp = datasets.timepoint_pairing(n_subjects=1, n_times=30)
    ordered = tp.compare("correlation", by="method", unit="time")
    note = ordered.test("wilcoxon", assume_independent=True).to_markdown()
    assert "Positions along 'time' treated as independent observations (assume_independent=True)." in note


def test_mcnemar_statistic_is_a_count():
    s = syn.Study()
    rng = np.random.default_rng(1)
    s.add(
        "ok",
        pd.DataFrame(
            {
                "subject": np.repeat([f"s{i:02d}" for i in range(20)], 2),
                "cond": ["u", "v"] * 20,
                "ok": rng.random(40) < np.tile([0.8, 0.3], 20),
            }
        ),
        level="subject",
    )
    pretty = s.compare("ok", by="cond").test("mcnemar").to_frame(pretty=True)
    assert pretty.iloc[0]["b"].isdigit()


# -- Estimates ---------------------------------------------------------------------------------


def test_pretty_group_estimates():
    study = datasets.case_control(n_per_group=10)
    e = study.compare("score", by="group").estimate("median")
    pretty = e.to_frame(pretty=True)
    assert list(pretty.columns) == ["group", "Median [95% CI]", "n"]
    row = e.table.iloc[0]
    assert pretty.iloc[0]["Median [95% CI]"] == format_estimate(
        row["estimate"], row["ci_low"], row["ci_high"]
    )
    assert e.to_markdown().endswith("*Note.* Analytic intervals. Not pre-specified.")


def test_pretty_pair_estimates_and_vs():
    study = datasets.case_control(n_per_group=10)
    e = study.compare("score", by="group", reference="patient").estimate("mean_diff", ci=None)
    assert list(e.to_frame(pretty=True).columns) == ["Pair", "Mean difference", "n"]
    vs = e.to_frame(pretty=True, vs=True)
    assert list(vs.columns) == ["Reference", "Competitor", "Mean difference", "n"]
    boot = study.compare("score", by="group").estimate(
        "cles", ci="bootstrap", n_boot=50, interval="percentile"
    )
    assert "Bootstrap percentile intervals (50 draws, seed 0)." in boot.to_markdown()


def test_estimates_along_and_effective_sample_size():
    study = datasets.timepoint_pairing(n_subjects=1, n_times=40)
    e = study.compare("correlation", by="method", unit="time").estimate("mean")
    pretty = e.to_frame(pretty=True)
    assert list(pretty.columns) == ["method", "Mean [95% CI]", "n", "n_eff"]
    assert "using the effective sample size" in e.to_markdown()
    along = datasets.longitudinal(n_per_group=5).compare_along("weight", by="group", along="week")
    table = along.estimate("mean_diff").to_frame(pretty=True)
    assert list(table.columns) == ["Pair", "week", "Mean difference [95% CI]", "n"]


# -- Omnibus, cluster, normality, describe -----------------------------------------------------


def _eeg():
    study = datasets.method_comparison(n_subjects=8)
    return study.compare("error", by="method", subset={"sensors": "eeg"}, reduce={"source": "median"})


def test_pretty_omnibus():
    r = _eeg().test("rm_anova")
    pretty = r.to_frame(pretty=True)
    assert list(pretty.columns) == ["F", "df", "p", "n", "k", "Partial η²"]
    row = r.table.iloc[0]
    assert pretty.iloc[0]["df"] == f"{row['df1']:.0f}, {row['df2']:.0f}"
    assert "Repeated-measures ANOVA across 3 groups of 'method'" in r.to_markdown()
    kruskal = datasets.case_control(n_per_group=10).compare("score", by="group").test("kruskal")
    assert list(kruskal.to_frame(pretty=True).columns) == ["H", "df", "p", "n", "k", "ε²"]


def test_pretty_cluster():
    study = datasets.simulation_benchmark(n_regions=10, n_runs=2, n_boot=2)
    q = study.compare_along("accuracy", by="method", along="snr", reduce={"run": "mean"}, reference="wcset")
    r = q.test("cluster_permutation", n_permutations=100)
    pretty = r.to_frame(pretty=True)
    assert list(pretty.columns[:4]) == ["Pair", "snr", "Mass", "p"] and pretty.columns[-1] == "n"
    assert ("p (holm)" in pretty.columns) == (r.method["correction"]["size"] > 1)
    assert f"wcset {M} a" in pretty["Pair"].tolist()
    assert pretty.loc[pretty["Pair"] == f"wcset {M} a", "snr"].item() == "0\u201320"
    text = r.to_markdown()
    assert "Cluster permutation test along 'snr' (100 sign flips, seed 0" in text
    assert "Mass: sum of the t values of the cluster." in text
    pair = r.correct("holm", family="pair").to_markdown()
    assert "across 2 pairs (smallest cluster p of each)" in pair


def test_pretty_normality():
    paired = _eeg().test("shapiro")
    pretty = paired.to_frame(pretty=True)
    assert list(pretty.columns) == ["Differences", "W", "p", "n"]
    assert "Shapiro-Wilk test of each pair's differences" in paired.to_markdown()
    groups = datasets.case_control(n_per_group=10).distribution("score", by="group").test("shapiro")
    assert list(groups.to_frame(pretty=True).columns) == ["group", "W", "p", "n"]
    assert "per group" in groups.to_markdown()
    assert "p (holm)" in groups.correct("holm").to_frame(pretty=True).columns


def test_pretty_describe():
    d = datasets.case_control(n_per_group=10).compare("score", by="group").describe()
    pretty = d.to_frame(pretty=True)
    assert list(pretty.columns) == ["group", "n", "Mean (SD)", "Median [IQR]", "Range"]
    row = d.table.iloc[0]
    assert pretty.iloc[0]["Mean (SD)"] == f"{format_number(row['mean'])} ({format_number(row['sd'])})"
    assert pretty.iloc[0]["Median [IQR]"] == format_estimate(row["median"], row["q1"], row["q3"])
    assert d.to_markdown().endswith(f"SD with n {M} 1; quartiles by linear interpolation. Not pre-specified.")


def test_omnibus_estimates_have_no_group_column():
    e = _eeg().estimate("kendalls_w", ci=None)
    assert list(e.to_frame(pretty=True).columns) == ["Kendall's W", "n"]
