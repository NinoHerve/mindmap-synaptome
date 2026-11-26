import json
import zipfile

import numpy as np
import pandas as pd
import pytest

import synaptome as syn
from synaptome.io import FORMAT_VERSION

pytestmark = pytest.mark.filterwarnings("ignore::synaptome.InferenceNotice")


@pytest.fixture
def study(tmp_path):
    s = syn.Study(
        "Étude pilote",
        investigators=["Ada"],
        license="CC-BY-4.0",
        start_date="2026-01-01",
        extra={"grant": 7},
    )
    s.protocol.update(arms=["placebo", "drug"], planned_n=40, inclusion="adults")
    s.units.define("site > subject > session")
    s.units.define("trial < session * stimulus")

    s.add_units("site", pd.DataFrame({"site": ["A", "B"], "country": ["CH", "FR"]}))
    s.variables.define("group", level="subject", dtype="category", categories=("placebo", "drug"))
    s.variables.define(
        "pain", level="subject", dtype="category", scale="ordinal", categories=("low", "mid", "high")
    )
    s.add_units(
        "subject",
        pd.DataFrame(
            {
                "site": ["A", "A", "B"],
                "subject": ["s1", "sujet-é", "s1"],  # s1 exists at both sites
                "group": ["placebo", "drug", "drug"],
                "pain": ["low", None, "high"],
                "age": pd.Series([30, None, 41], dtype="Int64"),
                "smoker": pd.Series([True, None, False], dtype="boolean"),
                "note": ["ok", None, "late"],
                "inclusion": pd.to_datetime(["2026-01-05", "2026-01-06", "2026-02-01"]),
            }
        ),
    )
    # ragged curves: subjects measured at different times, with a missing value
    s.add(
        "weight",
        pd.DataFrame(
            {
                "site": ["A", "A", "A", "B"],
                "subject": ["s1", "s1", "sujet-é", "s1"],
                "time": [0.0, 4.0, 0.0, 2.0],
                "weight": [70.5, np.nan, 61.0, 80.0],
            }
        ),
    )
    s.add_units(
        "session",
        pd.DataFrame({"site": ["A", "B"], "subject": ["s1", "s1"], "session": [1, 1]}),
    )
    trials = pd.DataFrame(
        {
            "site": ["A", "A", "B"],
            "subject": ["s1", "s1", "s1"],
            "session": [1, 1, 1],
            "stimulus": ["x", "y", "x"],
            "trial": [1, 2, 1],  # trial 1 under two different sessions
        }
    )
    trials["rt"] = [0.31, 0.42, 0.28]
    s.add("rt", trials)
    s.variables.update(
        "rt", measurement_unit="s", description="Reaction time", provenance={"pipeline": "psychopy", "v": 3}
    )
    s.variables.define("score", level="subject", dims=["item"])  # defined, no values

    doc = tmp_path / "protocol.txt"
    doc.write_text("Protocol v1")
    big = tmp_path / "recording.bin"
    big.write_bytes(b"\x00" * 128)
    s.attachments.add("protocol", doc, description="Signed protocol")
    s.attachments.add("raw", big, embed=False)
    return s


def assert_same_study(a: syn.Study, b: syn.Study, variables=None):
    assert a.info.to_dict() == b.info.to_dict()
    assert a.protocol.to_dict() == b.protocol.to_dict()
    assert a.protocol.registrations().equals(b.protocol.registrations())
    assert a.units.levels_to_list() == b.units.levels_to_list()
    for level in a.units.levels:
        pd.testing.assert_frame_equal(a.units.ids(level.name), b.units.ids(level.name))
    names = list(a.variables) if variables is None else variables
    assert [a.variables[n].to_dict() for n in names] == [b.variables[n].to_dict() for n in b.variables]
    for n in names:
        pd.testing.assert_frame_equal(a.to_df(n), b.to_df(n))
        assert a.added_at(n) == b.added_at(n)
        assert a.first_added_at(n) == b.first_added_at(n)
    assert [a.attachments[n].to_dict() for n in a.attachments] == [
        b.attachments[n].to_dict() for n in b.attachments
    ]
    for n in a.attachments:
        assert a.attachments[n].data == b.attachments[n].data


@pytest.mark.parametrize("name", ["study_folder", "study.syn"])
def test_round_trip(study, tmp_path, name):
    path = study.save(tmp_path / name)
    loaded = syn.load(path)
    assert_same_study(study, loaded)
    assert loaded.variables["pain"].categories == ("low", "mid", "high")
    assert loaded.to_df("pain")["pain"].cat.ordered


def test_zip_is_a_single_file_and_folder_is_a_tree(study, tmp_path):
    study.save(tmp_path / "s.syn")
    assert (tmp_path / "s.syn").is_file()
    with zipfile.ZipFile(tmp_path / "s.syn") as zf:
        names = set(zf.namelist())
        assert all(info.compress_type == zipfile.ZIP_STORED for info in zf.infolist())
    assert {"manifest.json", "study.json", "units/subject.parquet", "values/rt.parquet"} <= names
    assert "attachments/protocol/protocol.txt" in names

    study.save(tmp_path / "s")
    assert (tmp_path / "s" / "values" / "weight.parquet").is_file()
    assert not list(tmp_path.glob(".syn-tmp-*"))  # temporary folders cleaned up


def test_values_open_with_plain_pandas(study, tmp_path):
    study.save(tmp_path / "s")
    df = pd.read_parquet(tmp_path / "s" / "values" / "rt.parquet")
    assert df.columns.tolist() == ["site", "subject", "session", "stimulus", "trial", "rt"]
    assert df["rt"].tolist() == [0.31, 0.42, 0.28]
    weight = pd.read_parquet(tmp_path / "s" / "values" / "weight.parquet")
    assert weight.columns.tolist() == ["site", "subject", "time", "weight"]


def test_parquet_files_carry_their_definition(study, tmp_path):
    import pyarrow.parquet as pq

    study.save(tmp_path / "s")
    meta = json.loads(pq.read_schema(tmp_path / "s" / "values" / "rt.parquet").metadata[b"synaptome"])
    assert meta["variable"]["measurement_unit"] == "s"
    assert meta["key_columns"] == ["site", "subject", "session", "stimulus", "trial"]
    units = json.loads(pq.read_schema(tmp_path / "s" / "units" / "trial.parquet").metadata[b"synaptome"])
    assert units["level"]["parents"] == ["session", "stimulus"]


def test_peek_reads_only_the_manifest(study, tmp_path):
    path = study.save(tmp_path / "s.syn")
    info = syn.peek(path)
    assert info["title"] == "Étude pilote"
    assert info["levels"] == {"site": 2, "subject": 3, "session": 2, "stimulus": 2, "trial": 3}
    assert info["variables"]["weight"] == {
        "level": "subject",
        "dims": ["time"],
        "dtype": "float",
        "n_values": 4,
    }
    assert info["attachments"] == ["protocol", "raw"]
    assert set(info["software"]) == {"python", "numpy", "pandas", "pyarrow"}


def test_partial_load(study, tmp_path):
    path = study.save(tmp_path / "s.syn")
    part = syn.load(path, variables=["rt"])
    assert part.variables.names == ["rt"]
    assert part.units.n_units("subject") == 3  # all units are always loaded
    pd.testing.assert_frame_equal(part.to_df("rt"), study.to_df("rt"))
    with pytest.raises(KeyError, match="No variable"):
        syn.load(path, variables=["nope"])


def test_empty_study_round_trip(tmp_path):
    empty = syn.Study()
    loaded = syn.load(empty.save(tmp_path / "e.syn"))
    assert loaded.title == "Untitled study"
    assert len(loaded.variables) == 0
    assert len(loaded.units) == 0


def test_case_insensitive_names_get_distinct_files(tmp_path):
    s = syn.Study()
    s.add("Weight", 1.0, subject="s1")
    s.add("weight", 2.0, subject="s1")
    path = s.save(tmp_path / "s")
    files = sorted(p.name for p in (path / "values").iterdir())
    assert files == ["Weight.parquet", "weight__2.parquet"]
    loaded = syn.load(path)
    assert loaded.to_df("weight")["weight"].tolist() == [2.0]


# -- Safety ---------------------------------------------------------------------------------------


def test_existing_save_needs_overwrite(study, tmp_path):
    path = study.save(tmp_path / "s.syn")
    with pytest.raises(FileExistsError, match="overwrite=True"):
        study.save(path)
    smaller = study.select(variables="rt")
    smaller.save(path, overwrite=True)
    assert syn.peek(path)["variables"].keys() == {"rt"}

    folder = study.save(tmp_path / "f")
    smaller.save(folder, overwrite=True)
    assert syn.peek(folder)["variables"].keys() == {"rt"}
    assert not list(tmp_path.glob(".f.old-*"))


@pytest.mark.parametrize("kind", ["folder", "file"])
def test_never_overwrites_something_that_is_not_a_save(study, tmp_path, kind):
    target = tmp_path / ("data" if kind == "folder" else "data.syn")
    if kind == "folder":
        target.mkdir()
        (target / "precious.txt").write_text("keep me")
    else:
        target.write_text("keep me")
    with pytest.raises(ValueError, match="isn't a synaptome save"):
        study.save(target, overwrite=True)
    assert target.exists()


def test_failed_save_keeps_previous_version(study, tmp_path, monkeypatch):
    path = study.save(tmp_path / "s.syn")
    before = path.read_bytes()

    def broken(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr("synaptome.io.syn._write_parquet", broken)
    with pytest.raises(RuntimeError, match="disk full"):
        study.save(path, overwrite=True)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob(".syn-tmp-*"))


def test_load_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        syn.load(tmp_path / "missing.syn")
    (tmp_path / "plain").mkdir()
    with pytest.raises(ValueError, match="no manifest"):
        syn.load(tmp_path / "plain")


def test_newer_format_is_refused(study, tmp_path):
    path = study.save(tmp_path / "s")
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["format_version"] = FORMAT_VERSION + 1
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Upgrade synaptome"):
        syn.load(path)


def test_hand_edited_values_are_validated_on_load(study, tmp_path):
    path = study.save(tmp_path / "s")
    rt = pd.read_parquet(path / "values" / "rt.parquet")
    rt["rt"] = rt["rt"].astype(str)
    rt.to_parquet(path / "values" / "rt.parquet")
    with pytest.raises(TypeError, match="strings"):
        syn.load(path)


def test_corrupted_attachment_is_detected(study, tmp_path):
    path = study.save(tmp_path / "s")
    (path / "attachments" / "protocol" / "protocol.txt").write_text("tampered")
    with pytest.raises(ValueError, match="corrupted"):
        syn.load(path)


# -- Attachments ----------------------------------------------------------------------------------------


def test_attachments(study, tmp_path):
    proto = study.attachments["protocol"]
    assert proto.embedded
    assert proto.read_bytes() == b"Protocol v1"
    assert proto.media_type == "text/plain"
    raw = study.attachments["raw"]
    assert not raw.embedded
    assert raw.verify()
    (tmp_path / "recording.bin").write_bytes(b"changed")
    assert not raw.verify()
    with pytest.raises(ValueError, match="changed"):
        raw.read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        study.attachments.add("protocol", tmp_path / "protocol.txt")
    with pytest.raises(ValueError, match="Invalid attachment name"):
        study.attachments.add("my file", tmp_path / "protocol.txt")
    with pytest.raises(FileNotFoundError):
        study.attachments.add("x", tmp_path / "nope.txt")
    study.attachments.remove("raw")
    assert list(study.attachments) == ["protocol"]
    assert "protocol.txt" in repr(study.attachments)


@pytest.fixture
def benchmark():
    s = syn.Study("Benchmark")
    s.units.define("region > run")
    s.add(
        "accuracy",
        pd.DataFrame({"region": [1, 1], "run": [1, 2], "method": ["a", "a"], "accuracy": [0.5, 0.7]}),
    )
    draws = pd.DataFrame(
        {
            "region": 1,
            "run": [1, 1, 2, 2],
            "method": "a",
            "draw": [0, 1, 0, 1],
            "accuracy_boot": [0.4, 0.6, 0.8, 0.6],
        }
    )
    s.variables.define(
        "accuracy_boot",
        level="run",
        dims=["method", syn.study.Dim("draw", kind="replicate")],
        replicates_of="accuracy",
    )
    s.add("accuracy_boot", draws)
    s.variables.define(
        "accuracy_jack",
        level="run",
        dims=["method", syn.study.Dim("left_out", kind="jackknife")],
        replicates_of="accuracy",
    )
    s.add("note", pd.DataFrame({"region": [1], "note": ["ok"]}))
    return s


@pytest.mark.parametrize("name", ["bench_folder", "bench.syn"])
def test_replicates_round_trip(benchmark, tmp_path, name):
    loaded = syn.load(benchmark.save(tmp_path / name))
    assert_same_study(benchmark, loaded)
    assert loaded.variables["accuracy_boot"].replicate_dim.kind == "replicate"
    assert loaded.variables["accuracy_jack"].replicates_of == "accuracy"


def test_partial_load_brings_the_replicated_variable(benchmark, tmp_path):
    path = benchmark.save(tmp_path / "b.syn")
    part = syn.load(path, variables=["accuracy_boot", "note"])
    assert part.variables.names == ["accuracy", "accuracy_boot", "note"]
    pd.testing.assert_frame_equal(part.to_df("accuracy_boot"), benchmark.to_df("accuracy_boot"))


def test_dimension_scales_round_trip(tmp_path):
    s = syn.Study()
    s.units.define("subject")
    s.variables.define(
        "amp", level="subject", dims=[syn.study.Dim("channel", scale="nominal"), syn.study.Dim("time")]
    )
    s.add("amp", pd.DataFrame({"subject": ["a", "a"], "channel": [1, 2], "time": [0, 0], "amp": [1.0, 2.0]}))
    loaded = syn.load(s.save(tmp_path / "scales.syn"))
    assert [d.scale for d in loaded.variables["amp"].dims] == ["nominal", None]


# -- Pre-specified questions (format 2) ---------------------------------------------------------


@pytest.fixture
def registered():
    study = syn.datasets.crossover(n_subjects=8)
    study.protocol.add_question(study.compare("score", by="condition", title="Score / condition"), "primary")
    q = study.compare("heart_rate", by="condition", title="heart rate")
    study.protocol.add_question(q, "secondary")
    study.protocol.add_question(q, replace=True, reason="same, re-registered")
    return study


@pytest.mark.parametrize("name", ["study_folder", "study.syn"])
def test_questions_survive_save_and_load(registered, tmp_path, name):
    loaded = syn.load(registered.save(tmp_path / name))
    assert_same_study(registered, loaded)
    assert list(loaded.protocol.questions) == ["Score / condition", "heart rate"]
    for title in loaded.protocol.questions:
        before, after = registered.protocol.questions[title], loaded.protocol.questions[title]
        assert after.to_dict() == before.to_dict()
        assert after.data_key == before.data_key
        assert loaded.protocol.registration(title) == registered.protocol.registration(title)
    assert loaded.protocol.amendments == registered.protocol.amendments
    assert loaded.protocol.amendments[0]["reason"] == "same, re-registered"


def test_question_files_and_peek(registered, tmp_path):
    path = registered.save(tmp_path / "s.syn")
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        entry = json.loads(zf.read("questions/Score_condition.json"))
    assert "questions/heart_rate.json" in names
    assert entry["title"] == "Score / condition" and entry["status"] == "primary"
    assert syn.peek(path)["questions"] == {"Score / condition": "primary", "heart rate": "secondary"}
    assert json.loads(zipfile.ZipFile(path).read("manifest.json"))["format_version"] == FORMAT_VERSION == 2


def test_partial_load_keeps_every_registration(registered, tmp_path):
    loaded = syn.load(registered.save(tmp_path / "s.syn"), variables=["score"])
    assert list(loaded.protocol.questions) == ["Score / condition", "heart rate"]
    assert loaded.protocol.questions["Score / condition"].outcome == "score"
    with pytest.raises(KeyError, match="'heart rate' can't be rebuilt on this study: Unknown variable"):
        loaded.protocol.questions["heart rate"]


def test_format_1_files_still_load(registered, tmp_path):
    folder = registered.save(tmp_path / "old")
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["format_version"] = 1
    manifest.pop("questions")
    (folder / "manifest.json").write_text(json.dumps(manifest))
    meta = json.loads((folder / "study.json").read_text())
    meta.pop("first_added_at")
    meta["protocol"].pop("amendments")
    (folder / "study.json").write_text(json.dumps(meta))
    loaded = syn.load(folder)
    assert len(loaded.protocol.questions) == 0 and loaded.protocol.amendments == []
    assert loaded.first_added_at("score") is None  # not recorded: unknown, never "now"
    assert loaded.added_at("score") == registered.added_at("score")
    assert "questions" in syn.peek(folder) and syn.peek(folder)["questions"] == {}
