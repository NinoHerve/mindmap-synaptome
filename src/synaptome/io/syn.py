"""
Saving and loading studies: the `.syn` format.

A study is saved as a folder, or as the same tree in a single zip file when
the path ends with `.syn`:

```
manifest.json               format, versions, contents (levels, variables, questions, attachments)
study.json                  info, protocol (with its amendment log), levels, data dictionary, when
                            values were first and last added
units/<level>.parquet       one row per unit: its id and its ancestors' ids
values/<variable>.parquet   one row per value: unit ids, dimension coordinates, the value
questions/<title>.json      pre-specified questions of the protocol (title, status, time, spec)
attachments/<name>/<file>   embedded attachments
```

Format 2 added `questions/` and the first-added times; format 1 files still load (no questions, and no
first-added times, so results read from them have an "unknown" timing).

Every Parquet file can be read without synaptome (pandas, polars, R `arrow`,
MATLAB, DuckDB) and carries its own definition in its key-value metadata.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import platform
import re
import shutil
import tempfile
import uuid
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .._utils import json_default
from ._atomic import atomic_replace

if TYPE_CHECKING:
    from ..study import Study

__all__ = ["FORMAT_VERSION", "load", "peek", "save"]

FORMAT = "synaptome"
FORMAT_VERSION = 2
_META_KEY = b"synaptome"
ZIP_SUFFIX = ".syn"


# ---------------------------------------------------------------------------
# Writing.
# ---------------------------------------------------------------------------


def save(study: Study, path: str | Path, overwrite: bool = False) -> Path:
    """
    Saves a study. A path ending with `.syn` gives a single zip file; any other path gives a folder.

    The save is all-or-nothing: everything is written to a temporary location first, then moved into
    place, so an interrupted save never leaves a half-written study (an existing one is kept intact).

    Parameters
    ----------
    study: Study

    path: str | Path

    overwrite: bool, optional
        Replace an existing save at `path` (default False). Only previous synaptome saves are ever
        replaced: any other file or folder at `path` raises.

    Returns
    -------
    Path
        Where the study was saved.
    """
    path = Path(path)
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} already exists. Use overwrite=True to replace it.")
        if not _is_saved_study(path):
            raise ValueError(f"Refusing to overwrite {path}: it isn't a synaptome save.")
    path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".syn-tmp-") as tmp:
        tree = Path(tmp) / "study"
        tree.mkdir()
        _write_tree(study, tree)
        if path.suffix == ZIP_SUFFIX:
            atomic_replace(path, lambda target: _zip_tree(tree, target))
        elif path.exists():
            backup = path.with_name(f".{path.name}.old-{uuid.uuid4().hex[:8]}")
            path.rename(backup)
            tree.rename(path)
            shutil.rmtree(backup)
        else:
            tree.rename(path)
    return path


def _write_tree(study: Study, root: Path) -> None:
    files = _FileNames()
    levels, variables, attachments = {}, {}, {}

    (root / "units").mkdir()
    for level in study.units.levels:
        rel = files.claim("units", level.name, ".parquet")
        ids = study.units.ids(level.name)
        _write_parquet(ids, root / rel, {"kind": "units", "level": level.to_dict()})
        levels[level.name] = {"file": rel, "n_units": len(ids)}

    (root / "values").mkdir()
    for name in study.variables:
        var = study.variables[name]
        rel = files.claim("values", name, ".parquet")
        df = study.to_df(name)
        meta = {
            "kind": "values",
            "variable": var.to_dict(),
            "key_columns": study.units.key_columns(var.level),
        }
        _write_parquet(df, root / rel, meta)
        variables[name] = {
            "file": rel,
            "level": var.level,
            "dims": list(var.dim_names),
            "dtype": var.dtype,
            "n_values": len(df),
        }

    for name in study.attachments:
        item = study.attachments[name]
        entry = item.to_dict()
        if item.embedded:
            rel = f"{files.claim('attachments', name, '')}/{item.filename}"
            (root / rel).parent.mkdir(parents=True)
            (root / rel).write_bytes(item.data)
            entry["file"] = rel
        attachments[name] = entry

    questions = {}
    registrations = study.protocol._registrations
    if registrations:
        (root / "questions").mkdir()
    for title, registration in registrations.items():
        rel = files.claim("questions", _safe_stem(title), ".json")
        _write_json(root / rel, registration.to_dict())
        questions[title] = {"file": rel, "status": registration.status, "kind": registration.spec.get("kind")}

    added_at = {n: t.isoformat() for n, t in study._values.added_at.items() if n in study.variables}
    first_added_at = {
        n: t.isoformat() for n, t in study._values.first_added_at.items() if n in study.variables
    }
    _write_json(
        root / "study.json",
        {
            "info": study.info.to_dict(),
            "protocol": study.protocol.to_dict(),
            "levels": study.units.levels_to_list(),
            "variables": study.variables.to_list(),
            "added_at": added_at,
            "first_added_at": first_added_at,
        },
    )
    _write_json(
        root / "manifest.json",
        {
            "format": FORMAT,
            "format_version": FORMAT_VERSION,
            "synaptome_version": _synaptome_version(),
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "software": _software_versions(),
            "title": study.info.title,
            "levels": levels,
            "variables": variables,
            "questions": questions,
            "attachments": attachments,
        },
    )


def _safe_stem(name: str) -> str:
    """A file name for a free-text title (`"Slope / group"` -> `"Slope_group"`)."""
    return re.sub(r"[^\w.-]+", "_", name).strip("._") or "question"


class _FileNames:
    """Unique file names per folder, also on case-insensitive file systems (macOS, Windows)."""

    def __init__(self) -> None:
        self._taken: set[str] = set()

    def claim(self, folder: str, stem: str, suffix: str) -> str:
        candidate, i = stem, 1
        while f"{folder}/{candidate}{suffix}".lower() in self._taken:
            i += 1
            candidate = f"{stem}__{i}"
        rel = f"{folder}/{candidate}{suffix}"
        self._taken.add(rel.lower())
        return rel


def _write_parquet(df: pd.DataFrame, path: Path, meta: dict) -> None:
    table = pa.Table.from_pandas(df, preserve_index=False)
    payload = json.dumps({"format_version": FORMAT_VERSION, **meta}, default=json_default).encode()
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), _META_KEY: payload})
    pq.write_table(table, path)


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")


def _zip_tree(tree: Path, target: Path) -> None:
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED) as zf:
        for file in sorted(p for p in tree.rglob("*") if p.is_file()):
            zf.write(file, arcname=file.relative_to(tree).as_posix())


def _synaptome_version() -> str:
    from .. import __version__

    return __version__


def _software_versions() -> dict:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyarrow": pa.__version__,
    }


# ---------------------------------------------------------------------------
# Reading.
# ---------------------------------------------------------------------------


class _Source:
    """Read access to a saved study, folder or zip."""

    def __init__(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"No saved study at {path}.")
        self.path = path
        self._zip = zipfile.ZipFile(path) if path.is_file() else None

    def read_bytes(self, rel: str) -> bytes:
        if self._zip is not None:
            try:
                return self._zip.read(rel)
            except KeyError:
                raise FileNotFoundError(f"{self.path} has no member {rel}.") from None
        file = self.path / rel
        if not file.is_file():
            raise FileNotFoundError(f"{self.path} has no file {rel}.")
        return file.read_bytes()

    def read_json(self, rel: str) -> Any:
        return json.loads(self.read_bytes(rel).decode("utf-8"))

    def read_parquet(self, rel: str) -> pd.DataFrame:
        return pq.read_table(io.BytesIO(self.read_bytes(rel))).to_pandas()

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()

    def __enter__(self) -> _Source:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _is_saved_study(path: Path) -> bool:
    try:
        with _Source(path) as src:
            return src.read_json("manifest.json").get("format") == FORMAT
    except (
        FileNotFoundError,
        zipfile.BadZipFile,
        json.JSONDecodeError,
        UnicodeDecodeError,
        IsADirectoryError,
    ):
        return False


def _read_manifest(src: _Source) -> dict:
    try:
        manifest = src.read_json("manifest.json")
    except FileNotFoundError:
        raise ValueError(f"{src.path} isn't a synaptome save (no manifest.json).") from None
    if manifest.get("format") != FORMAT:
        raise ValueError(f"{src.path} isn't a synaptome save.")
    version = manifest.get("format_version")
    if not isinstance(version, int) or version > FORMAT_VERSION:
        raise ValueError(
            f"{src.path} uses format version {version}; this synaptome reads up to {FORMAT_VERSION}. "
            f"Upgrade synaptome to open it."
        )
    return manifest


def peek(path: str | Path) -> dict:
    """
    What a saved study contains, read from its manifest only (no data is loaded).

    Returns
    -------
    dict
        `title`, `created_at`, `synaptome_version`, `software`, `levels` (`{name: n_units}`), `variables`
        (`{name: {level, dims, dtype, n_values}}`), `questions` (`{title: status}`, the pre-specified
        questions) and `attachments` (names).
    """
    with _Source(Path(path)) as src:
        manifest = _read_manifest(src)
    return {
        "title": manifest["title"],
        "created_at": manifest["created_at"],
        "synaptome_version": manifest["synaptome_version"],
        "software": manifest["software"],
        "levels": {name: entry["n_units"] for name, entry in manifest["levels"].items()},
        "variables": {
            name: {k: entry[k] for k in ("level", "dims", "dtype", "n_values")}
            for name, entry in manifest["variables"].items()
        },
        "questions": {title: entry["status"] for title, entry in manifest.get("questions", {}).items()},
        "attachments": list(manifest["attachments"]),
    }


def load(path: str | Path, variables: list[str] | None = None) -> Study:
    """
    Loads a saved study (folder or `.syn` file).

    Parameters
    ----------
    path: str | Path

    variables: list of str, optional
        Load only these variables (definitions and values); by default all of them. The variable that a
        requested replicate variable replicates is loaded too. Units, identity, protocol (with every
        pre-specified question) and attachments are always loaded.

    Returns
    -------
    Study
    """
    from ..study import Study
    from ..study.attachments import Attachment
    from ..study.info import StudyInfo
    from ..study.protocol import Protocol
    from ..study.units import Level
    from ..study.variables import Variable

    with _Source(Path(path)) as src:
        manifest = _read_manifest(src)
        meta = src.read_json("study.json")

        wanted = list(manifest["variables"]) if variables is None else list(variables)
        unknown = [n for n in wanted if n not in manifest["variables"]]
        if unknown:
            raise KeyError(f"No variable(s) {unknown} in {path}. Saved: {list(manifest['variables'])}.")

        study = Study()
        study.info = StudyInfo.from_dict(meta["info"])
        registrations = [src.read_json(e["file"]) for e in manifest.get("questions", {}).values()]
        study.protocol = Protocol.from_dict(meta["protocol"], registrations)

        for item in meta["levels"]:
            level = Level.from_dict(item)
            study.units.add_level(level.name, level.parents, level.description)
        for level in study.units.levels:
            ids = src.read_parquet(manifest["levels"][level.name]["file"])
            if len(ids):
                study.units.add_units(level.name, ids)

        definitions = {d["name"]: d for d in meta["variables"]}
        targets = [definitions[n].get("replicates_of") for n in wanted]
        wanted += [t for t in dict.fromkeys(targets) if t is not None and t not in wanted]
        # Saved order puts each replicated variable before its replicates.
        wanted = [n for n in definitions if n in wanted]
        for name in wanted:
            study.variables.add(Variable.from_dict(definitions[name]))
        for name in wanted:
            df = src.read_parquet(manifest["variables"][name]["file"])
            if len(df):
                study.add(name, df, create_units=False)
        study._values.added_at = {
            n: dt.datetime.fromisoformat(t) for n, t in meta.get("added_at", {}).items() if n in wanted
        }
        # Format 1 didn't record it: unknown, never "now".
        study._values.first_added_at = {
            n: dt.datetime.fromisoformat(t) for n, t in meta.get("first_added_at", {}).items() if n in wanted
        }

        for name, entry in manifest["attachments"].items():
            data = src.read_bytes(entry["file"]) if entry["embedded"] else None
            if data is not None and hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError(f"Attachment {name!r} in {path} is corrupted (checksum mismatch).")
            fields = {
                k: entry[k] for k in ("name", "filename", "sha256", "size", "media_type", "description")
            }
            study.attachments._put(Attachment(**fields, path=entry["path"], data=data))
    return study
