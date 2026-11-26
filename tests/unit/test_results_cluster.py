import numpy as np
import pandas as pd
import pytest

import synaptome as syn
from synaptome import datasets, engine
from synaptome.results import ClusterResult

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")


@pytest.fixture(scope="module")
def bench():
    study = datasets.simulation_benchmark(n_regions=10, n_runs=2, n_boot=2)
    q = study.compare_along("accuracy", by="method", along="snr", reduce={"run": "mean"})  # 3 pairs
    return q.test("cluster_permutation", n_permutations=200)


def test_table_and_extras(bench):
    assert isinstance(bench, ClusterResult) and bench.family == "cluster"
    assert list(bench.table.columns) == [
        "a", "b", "start", "stop", "n_coordinates", "mass", "p", "p_corrected", "significant", "n",
    ]  # fmt: skip
    assert len(bench.verdict()) == 3
    assert set(bench.curve().columns) == {"a", "b", "snr", "t"}
    assert len(bench.curve()) == 3 * 4
    assert len(bench.null("a", "b")) == bench.method["n_permutations"]
    with pytest.raises(ValueError, match=r"\('x', 'y'\) isn't a pair of this result"):
        bench.curve("x", "y")


def test_cluster_family_equals_the_engine(bench):
    r = bench.correct("bonferroni")
    np.testing.assert_allclose(
        r.table["p_corrected"], engine.correct_pvalues(bench.table["p"], "bonferroni")[0]
    )
    assert r.method["correction"]["family"] == "cluster"
    pd.testing.assert_frame_equal(bench.correct("holm").table, bench.table)


def test_pair_family(bench):
    r = bench.correct("holm", family="pair")
    verdict = bench.verdict()
    smallest = verdict["p_min"].to_numpy()
    adjusted, _ = engine.correct_pvalues(smallest, "holm")
    by_pair = dict(zip(zip(verdict["a"], verdict["b"], strict=True), adjusted, strict=True))
    for row in r.table.to_dict("records"):
        assert row["p_corrected"] == pytest.approx(max(row["p"], by_pair[(row["a"], row["b"])]))
    assert r.method["correction"] == {"method": "holm", "alpha": 0.05, "family": "pair", "size": 3}
    assert r.verdict()["p_corrected"].notna().all()  # pairs without clusters count, as 1
    with pytest.raises(ValueError, match="Unknown family 'all'"):
        bench.correct(family="all")


def test_verdict_and_vs():
    study = datasets.simulation_benchmark(n_regions=10, n_runs=2, n_boot=2)
    q = study.compare_along("accuracy", by="method", along="snr", reduce={"run": "mean"}, reference="wcset")
    r = q.test("cluster_permutation", n_permutations=200, alternative="greater")
    v = r.verdict().set_index("b")
    assert v.loc["a", "significant"]  # planted: wcset beats a at every snr
    assert v.loc["a", "where"] == [(0.0, 20.0)]
    oriented = r.vs(reference="a")
    assert (oriented["alternative"] == "less").all()
    np.testing.assert_allclose(oriented["mass"], -r.table.loc[r.table["b"] == "a", "mass"])


def test_round_trip_and_correct_scope(tmp_path, bench):
    loaded = syn.load_result(bench.save(tmp_path / "c.synr"))
    assert isinstance(loaded, ClusterResult)
    pd.testing.assert_frame_equal(loaded.verdict(), bench.verdict())
    pd.testing.assert_frame_equal(loaded.curve(), bench.curve())
    with pytest.raises(TypeError, match="a cluster result has two families"):
        syn.correct([bench])
