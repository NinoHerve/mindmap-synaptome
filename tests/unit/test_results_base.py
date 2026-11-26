import datetime as dt
import json
import zipfile

import pandas as pd
import pytest

import synaptome as syn
from synaptome import datasets
from synaptome.results import EstimateResult, Result, load_result


@pytest.fixture(scope="module")
def study():
    return datasets.crossover(n_subjects=8)


@pytest.fixture(scope="module")
def result(study):
    q = study.compare("score", by="condition", reference="drug", title="Drug vs placebo")
    return q.estimate("mean_diff")


def test_fields(result, study):
    assert isinstance(result, Result) and result.kind == "estimate"
    assert result.title == "Drug vs placebo"
    assert result.question.outcome == "score"
    assert result.question_spec["kind"] == "compare"
    assert result.method["estimator"] == "mean_diff"
    assert result.data_key == result.question.data_key
    assert result.computed_at.tzinfo is not None
    assert (dt.datetime.now(dt.timezone.utc) - result.computed_at).total_seconds() < 60
    assert {"synaptome", "numpy", "scipy", "pandas", "python"} <= set(result.versions)
    assert result.versions["synaptome"] == syn.__version__
    assert result.elapsed >= 0


def test_values_are_copies(result):
    table = result.table
    table["estimate"] = 0.0
    assert result.table["estimate"].item() != 0.0
    spec = result.question_spec
    spec["title"] = "changed"
    assert result.title == "Drug vs placebo"


def test_repr(result):
    text = repr(result)
    assert text.startswith("EstimateResult: Drug vs placebo")
    assert "estimator=mean_diff" in text and "drug placebo" in text


def test_save_and_load_round_trip(result, study, tmp_path):
    path = result.save(tmp_path / "effect.synr")
    with zipfile.ZipFile(path) as zf:
        assert sorted(zf.namelist()) == ["manifest.json", "result.json", "table.parquet"]
        assert all(i.compress_type == zipfile.ZIP_STORED for i in zf.infolist())
        assert json.loads(zf.read("manifest.json"))["format"] == "synaptome-result"
    loaded = load_result(path, study=study)
    assert isinstance(loaded, EstimateResult)
    pd.testing.assert_frame_equal(loaded.table, result.table)
    assert loaded.method == result.method
    assert loaded.question_spec == result.question_spec
    assert loaded.data_key == result.data_key
    assert loaded.computed_at == result.computed_at
    assert loaded.question.data_key == result.data_key
    assert syn.load_result is load_result


def test_load_without_study_keeps_only_the_spec(result, tmp_path):
    loaded = load_result(result.save(tmp_path / "effect.synr"))
    assert loaded.question_spec["outcome"] == "score"
    with pytest.raises(ValueError, match=r"loaded without its study.*load_result\(path, study=study\)"):
        _ = loaded.question
    assert loaded.vs().shape[0] == 1  # vs() works from the spec alone


def test_overwrite_rules(result, tmp_path):
    path = result.save(tmp_path / "effect.synr")
    with pytest.raises(FileExistsError, match="Pass overwrite=True"):
        result.save(path)
    result.save(path, overwrite=True)
    other = tmp_path / "notes.synr"
    other.write_text("not a result")
    with pytest.raises(FileExistsError, match="isn't a synaptome result: it is never replaced"):
        result.save(other, overwrite=True)
    with pytest.raises(ValueError, match=r"saved as a \.synr file, got 'effect.zip'"):
        result.save(tmp_path / "effect.zip")


def test_load_errors(result, tmp_path):
    with pytest.raises(FileNotFoundError, match="No result file"):
        load_result(tmp_path / "missing.synr")
    bad = tmp_path / "bad.synr"
    bad.write_text("garbage")
    with pytest.raises(ValueError, match="isn't a synaptome result file"):
        load_result(bad)
    newer = tmp_path / "newer.synr"
    with zipfile.ZipFile(newer, "w") as zf:
        zf.writestr("manifest.json", json.dumps({"format": "synaptome-result", "format_version": 99}))
    with pytest.raises(ValueError, match="written by a newer synaptome"):
        load_result(newer)
