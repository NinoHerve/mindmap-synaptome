import json

import numpy as np
import pandas as pd
import pytest

from synaptome._utils import (
    filters_from_json,
    filters_to_dict,
    filters_to_json,
    freeze_filter,
    freeze_filters,
    is_arraylike,
    json_default,
    json_safe,
    sorted_filter,
)


@pytest.mark.parametrize("val", [[1], (1,), np.array([1]), pd.Series([1]), pd.Index([1])])
def test_is_arraylike_true(val):
    assert is_arraylike(val)


@pytest.mark.parametrize("val", [1, 1.5, "abc", None, True, np.float64(1.0), {"a": 1}])
def test_is_arraylike_false(val):
    assert not is_arraylike(val)


@pytest.mark.parametrize(
    ("val", "expected", "kind"),
    [
        (np.float64(1.5), 1.5, float),
        (np.int32(3), 3, int),
        (np.bool_(True), True, bool),
        (np.str_("a"), "a", str),
        ("plain", "plain", str),
    ],
)
def test_json_safe_converts_numpy_scalars(val, expected, kind):
    out = json_safe(val)
    assert out == expected
    assert type(out) is kind


def test_json_safe_timestamp():
    assert json_safe(pd.Timestamp("2026-01-02")) == "2026-01-02T00:00:00"


def test_json_default_serializes_numpy_and_rejects_unknown():
    assert json.loads(json.dumps({"a": np.int64(2)}, default=json_default)) == {"a": 2}
    with pytest.raises(TypeError, match="not JSON serializable"):
        json.dumps({"a": object()}, default=json_default)


def test_freeze_filter():
    assert freeze_filter(None) is None
    assert freeze_filter("a") == ("a",)
    assert freeze_filter(["b", "a"]) == ("b", "a")
    assert freeze_filter(np.array([1, 2])) == (1, 2)
    assert all(type(v) is int for v in freeze_filter(np.array([1, 2])))


def test_sorted_filter_handles_mixed_types_and_nan():
    assert sorted_filter(["b", 2, None, 1.5, "a"]) == (1.5, 2, "a", "b", None)
    assert sorted_filter("x") == ("x",)


def test_freeze_filters_is_order_independent_and_hashable():
    f1 = freeze_filters({"method": ["B", "A"], "subject": "s1"})
    f2 = freeze_filters({"subject": "s1", "method": ["A", "B"]})
    assert f1 == f2
    assert hash(f1) == hash(f2)
    assert freeze_filters(None) is None
    assert freeze_filters({}) is None


def test_filters_json_round_trip():
    frozen = freeze_filters({"method": ["B", "A"], "x": [1, 2], "none": None})
    restored = filters_from_json(json.loads(json.dumps(filters_to_json(frozen))))
    assert restored == frozen
    assert filters_to_json(None) is None
    assert filters_from_json(None) is None


def test_filters_to_dict():
    frozen = freeze_filters({"method": ["B", "A"], "subject": "s1"})
    assert filters_to_dict(frozen) == {"method": ["A", "B"], "subject": ["s1"]}
    assert filters_to_dict(None) == {}
