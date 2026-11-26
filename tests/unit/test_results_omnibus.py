import pandas as pd
import pytest

import synaptome as syn
from synaptome import datasets, engine
from synaptome.results import OmnibusResult

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")


@pytest.fixture(scope="module")
def friedman():
    study = datasets.method_comparison()
    q = study.compare("error", by="method", subset={"sensors": "eeg"}, reduce={"source": "median"})
    return q.test("friedman")


def test_one_row_with_its_effect_size(friedman):
    assert isinstance(friedman, OmnibusResult) and friedman.test == "friedman"
    assert list(friedman.table.columns) == [
        "statistic",
        "df",
        "p",
        "p_corrected",
        "significant",
        "n",
        "k",
        "kendalls_w",
    ]
    assert friedman.method["effect_sizes"] == {"kendalls_w": None}


def test_correct_and_correct_across_results(friedman):
    assert friedman.correct("bonferroni").table["p_corrected"].item() == friedman.table["p"].item()
    other = datasets.case_control(n_per_group=10).compare("score", by="group").test("kruskal")
    out = syn.correct([friedman, other], "bonferroni")
    p = pd.concat([friedman.table["p"], other.table["p"]]).to_numpy()
    assert [r.table["p_corrected"].item() for r in out] == pytest.approx(
        engine.correct_pvalues(p, "bonferroni")[0]
    )
    assert isinstance(out[0], OmnibusResult)


def test_vs_is_refused_and_round_trip(friedman, tmp_path):
    with pytest.raises(ValueError, match="an omnibus test has none"):
        friedman.to_frame(pretty=True, vs=True)
    loaded = syn.load_result(friedman.save(tmp_path / "f.synr"))
    assert isinstance(loaded, OmnibusResult)
    pd.testing.assert_frame_equal(loaded.table, friedman.table)
