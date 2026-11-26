"""
`data_key`: a fingerprint of the data a question read (its analysis table and the definitions behind it),
so a result can later be checked against the study (DESIGN.md 5.3, 9).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable

import pandas as pd

from .._utils import json_default
from ..study import Variable

__all__ = ["data_key", "definition_fingerprint"]

VERSION = "v1"
# Fields that change what the values mean; documentation (description, provenance, ...) is left out.
_FIELDS = ("name", "level", "dtype", "scale", "measurement_unit", "categories", "range", "replicates_of")
_DIM_FIELDS = ("name", "measurement_unit", "kind", "scale")


def definition_fingerprint(var: Variable) -> dict:
    """The fields of a definition that `data_key` depends on, as JSON-safe data."""
    data = var.to_dict()
    out = {k: data[k] for k in _FIELDS}
    out["dims"] = [{k: d[k] for k in _DIM_FIELDS} for d in data["dims"]]
    return out


def data_key(table: pd.DataFrame, definitions: Iterable[Variable]) -> str:
    """
    A hash of an analysis table and of the definitions it was read from.

    The table is sorted on all its columns first, so row order never matters. Definitions contribute
    only their meaning-bearing fields (`definition_fingerprint`): editing a description leaves the key
    unchanged; changing a range, a scale or a category does not.

    Parameters
    ----------
    table: pd.DataFrame

    definitions: iterable of Variable

    Returns
    -------
    str
        `"v1:<sha256 hex>"`.
    """
    columns = list(table.columns)
    canonical = table.copy()
    for c in columns:
        if isinstance(canonical[c].dtype, pd.CategoricalDtype):
            canonical[c] = canonical[c].astype(object)
    canonical = canonical.sort_values(columns, kind="stable", na_position="last").reset_index(drop=True)
    meta = {
        "columns": [str(c) for c in columns],
        "definitions": sorted((definition_fingerprint(v) for v in definitions), key=lambda d: d["name"]),
    }
    digest = hashlib.sha256()
    digest.update(json.dumps(meta, sort_keys=True, default=json_default).encode())
    digest.update(pd.util.hash_pandas_object(canonical, index=False).to_numpy().tobytes())
    return f"{VERSION}:{digest.hexdigest()}"
