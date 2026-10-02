import numpy as np
import pytest

from synaptome.io import atomic_replace


def _write_text(text):
    def write(p):
        p.write_text(text)

    return write


def test_atomic_replace_creates_and_replaces(tmp_path):
    target = tmp_path / "file.txt"
    atomic_replace(target, _write_text("first"))
    assert target.read_text() == "first"
    atomic_replace(target, _write_text("second"))
    assert target.read_text() == "second"
    assert [p.name for p in tmp_path.iterdir()] == ["file.txt"]


def test_atomic_replace_keeps_previous_content_on_failure(tmp_path):
    target = tmp_path / "file.txt"
    atomic_replace(target, _write_text("good"))

    def failing(p):
        p.write_text("partial")
        raise RuntimeError("crash mid-write")

    with pytest.raises(RuntimeError, match="crash"):
        atomic_replace(target, failing)
    assert target.read_text() == "good"
    assert [p.name for p in tmp_path.iterdir()] == ["file.txt"]


def test_atomic_replace_with_np_savez_keeps_suffix(tmp_path):
    target = tmp_path / "data.npz"
    atomic_replace(target, lambda p: np.savez(p, a=np.arange(3)))
    assert target.exists()
    np.testing.assert_array_equal(np.load(target)["a"], np.arange(3))
