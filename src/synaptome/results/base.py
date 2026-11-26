"""
`Result`: an answer to a question, as a plain value (DESIGN.md 9). It carries the question it answers,
the method and every setting used, its table, and the fingerprint of the data it read, so it can be
checked against the study at any time (`study.verify`). The study never holds results.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import pandas as pd

from .._utils import json_default
from ..io._atomic import atomic_replace

if TYPE_CHECKING:
    from ..questions import Question
    from ..study import Study

__all__ = ["RESULT_FORMAT", "RESULT_FORMAT_VERSION", "Result", "load_result"]

RESULT_FORMAT = "synaptome-result"
RESULT_FORMAT_VERSION = 1
SUFFIX = ".synr"
_KINDS: dict[str, type[Result]] = {}


def software_versions() -> dict:
    """Versions of synaptome and of the libraries that compute results."""
    import numpy as np
    import scipy

    from .. import __version__
    from ..io.syn import _software_versions

    return {
        "synaptome": __version__,
        **_software_versions(),
        "scipy": scipy.__version__,
        "numpy": np.__version__,
    }


class Result:
    """
    An answer to a question: a value, never stored in the study.

    Results are made by questions (`q.estimate(...)`, `q.test(...)`), not directly.

    Attributes
    ----------
    question: Question
        The question answered. A result loaded without its study only has `question_spec`.
    question_spec: dict
        The question as recorded (`Question.to_dict`).
    method: dict
        The method and every setting used (seed included).
    table: pd.DataFrame
        One row per group / pair (and coordinate). A copy.
    data_key: str
        The question's data fingerprint when the result was computed.
    computed_at: datetime
    versions: dict
        Software versions.
    elapsed: float
        Compute time, in seconds.
    timing: dict | None
        Whether the question was registered in the protocol before its data arrived (`"before data"`,
        `"after data"`, `"not pre-specified"`, `"unknown"`), with the times compared; see
        `results.timing.timing`. None for results saved before it was recorded.
    """

    kind: ClassVar[str] = "result"

    def __init__(
        self,
        question_spec: Mapping,
        method: Mapping,
        table: pd.DataFrame,
        data_key: str,
        computed_at: dt.datetime,
        versions: Mapping,
        elapsed: float,
        question: Question | None = None,
        extras: Mapping[str, pd.DataFrame] | None = None,
        timing: Mapping | None = None,
    ) -> None:
        self._spec = dict(question_spec)
        self._method = dict(method)
        self._table = table.reset_index(drop=True)
        self._data_key = data_key
        self._computed_at = computed_at
        self._versions = dict(versions)
        self._elapsed = float(elapsed)
        self._question = question
        self._extras = {k: v.reset_index(drop=True) for k, v in (extras or {}).items()}
        self._timing = None if timing is None else dict(timing)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _KINDS[cls.kind] = cls

    # -- fields -------------------------------------------------------------------------------

    @property
    def question(self) -> Question:
        """The question answered, rebuilt on its study (refused for a result loaded without one)."""
        if self._question is None:
            raise ValueError(
                "This result was loaded without its study, so only its question's spec is known "
                "(result.question_spec). Load it with syn.load_result(path, study=study) to rebuild it."
            )
        return self._question

    @property
    def question_spec(self) -> dict:
        """The question as recorded (`Question.to_dict`)."""
        return dict(self._spec)

    @property
    def title(self) -> str:
        """The question's title."""
        return self._spec.get("title", "")

    @property
    def method(self) -> dict:
        """The method and every setting used, seed and correction included (a copy)."""
        return dict(self._method)

    @property
    def table(self) -> pd.DataFrame:
        """The answer, one row per group, pair or cluster (a copy)."""
        return self._table.copy()

    @property
    def data_key(self) -> str:
        """The fingerprint of the data the question read when the result was computed."""
        return self._data_key

    @property
    def computed_at(self) -> dt.datetime:
        """When the result was computed (UTC)."""
        return self._computed_at

    @property
    def versions(self) -> dict:
        """Versions of synaptome and of the libraries that computed it."""
        return dict(self._versions)

    @property
    def elapsed(self) -> float:
        """Compute time, in seconds."""
        return self._elapsed

    @property
    def timing(self) -> dict | None:
        """Whether the question was registered before its data (see `results.timing`), or None."""
        return None if self._timing is None else dict(self._timing)

    def _describe_method(self) -> str:
        return ", ".join(f"{k}={v}" for k, v in self._method.items() if v is not None)

    def __repr__(self) -> str:
        with pd.option_context("display.width", 110, "display.max_columns", 20):
            table = self._table.to_string(index=False)
        when = f"\n  timing: {self._timing['timing']}" if self._timing else ""
        return f"{type(self).__name__}: {self.title}\n  {self._describe_method()}{when}\n{table}"

    def _replace(self, table: pd.DataFrame, method: Mapping) -> Result:
        """A copy with another table and method (same question, data key and times)."""
        return type(self)(
            self._spec,
            method,
            table,
            self._data_key,
            self._computed_at,
            self._versions,
            self._elapsed,
            question=self._question,
            extras=self._extras,
            timing=self._timing,
        )

    # -- figure ---------------------------------------------------------------------------------

    def plot(self, **kwargs: Any):
        """
        The usual figure of this result, drawn on its question's study: a comparison for a test, curves
        with clusters for a cluster test, a forest or points for an estimate, densities for a normality
        test, the groups for an omnibus test. Keywords go to that view (`study.plot.comparison`, ...).
        A result whose data changed since it was computed is refused.

        Returns
        -------
        synaptome.plot.Plot
        """
        from ..plot.results import plot_result

        return plot_result(self, **kwargs)

    # -- formatted tables ---------------------------------------------------------------------

    def _pretty(self, digits: int, vs: bool) -> pd.DataFrame:
        raise NotImplementedError

    def _notes(self, vs: bool) -> list[str]:
        return []

    def to_frame(self, pretty: bool = False, digits: int = 2, vs: bool = False) -> pd.DataFrame:
        """
        The table, as data (`pretty=False`, a copy of `table`) or ready to show (`pretty=True`): numbers
        rounded to `digits`, p values in APA style (`.032`, `< .001`), each estimate with its interval
        in one cell (`0.42 [0.12, 0.71]`), and the counts per row.

        Parameters
        ----------
        pretty: bool, optional
            Format for reading (default False: the raw table).

        digits: int, optional
            Decimals of statistics and estimates (default 2). p values always have 3.

        vs: bool, optional
            Pair results only: one row per competitor of the question's reference, oriented so that
            positive means the reference is better (see `vs()`).

        Returns
        -------
        pd.DataFrame
            Pretty: every cell a string.
        """
        from .format import check_digits

        check_digits(digits)
        if not pretty:
            return self.vs() if vs else self.table
        return self._pretty(digits, vs)

    def to_markdown(self, digits: int = 2, vs: bool = False) -> str:
        """
        The formatted table (`to_frame(pretty=True)`) as a Markdown table, followed by a note on the method
        (test, alternative, correction...), e.g. for a Quarto or Jupyter document.

        Parameters
        ----------
        digits: int, optional
            Decimals of statistics and estimates (default 2).

        vs: bool, optional
            Oriented on the question's reference (see `to_frame`).

        Returns
        -------
        str
        """
        from .format import markdown_table, timing_note

        text = markdown_table(self.to_frame(pretty=True, digits=digits, vs=vs))
        notes = [*self._notes(vs), *([timing_note(self._timing)] if self._timing else [])]
        return text + ("\n\n*Note.* " + " ".join(notes) if notes else "")

    # -- storage ------------------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Everything but the tables, as JSON-safe data."""
        return {
            "kind": self.kind,
            "question": self._spec,
            "method": self._method,
            "data_key": self._data_key,
            "computed_at": self._computed_at.isoformat(),
            "versions": self._versions,
            "elapsed": self._elapsed,
            "tables": sorted(self._extras),
            "timing": self._timing,
        }

    def save(self, path: str | Path, overwrite: bool = False) -> Path:
        """
        Saves the result on its own, as one `.synr` file (an uncompressed zip of `manifest.json`,
        `result.json`, `table.parquet` and one `<name>.parquet` per further table, e.g. the bootstrap
        test's `draws`). Reload with `synaptome.load_result`.

        Parameters
        ----------
        path: str | Path
            Must end with `.synr`.

        overwrite: bool, optional
            Replace an existing result file (default False). Other files are never replaced.

        Returns
        -------
        Path
        """
        path = Path(path)
        if path.suffix != SUFFIX:
            raise ValueError(f"A result is saved as a {SUFFIX} file, got {path.name!r}.")
        if path.exists():
            if not overwrite:
                raise FileExistsError(f"{path} exists. Pass overwrite=True to replace it.")
            if not _is_result_file(path):
                raise FileExistsError(f"{path} exists and isn't a synaptome result: it is never replaced.")
        manifest = {
            "format": RESULT_FORMAT,
            "format_version": RESULT_FORMAT_VERSION,
            "kind": self.kind,
            "synaptome_version": self._versions.get("synaptome"),
        }
        content = {
            "manifest.json": _dumps(manifest),
            "result.json": _dumps(self.to_dict()),
            "table.parquet": _parquet(self._table),
        }
        for name, frame in self._extras.items():
            content[f"{name}.parquet"] = _parquet(frame)

        def write(target: Path) -> None:
            with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED) as zf:
                for name, data in content.items():
                    zf.writestr(name, data)

        atomic_replace(path, write)
        return path


def load_result(path: str | Path, study: Study | None = None) -> Result:
    """
    Loads a result saved with `Result.save`.

    Parameters
    ----------
    path: str | Path

    study: Study, optional
        Rebuilds the result's question on this study (`result.question`). Without it, only
        `result.question_spec` is available. Loading doesn't check the data: use `study.verify(result)`.

    Returns
    -------
    Result
        Of the kind saved (e.g. `EstimateResult`).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No result file at {path}.")
    if not _is_result_file(path):
        raise ValueError(f"{path} isn't a synaptome result file (.synr).")
    with zipfile.ZipFile(path) as zf:
        manifest = json.loads(zf.read("manifest.json"))
        if manifest["format_version"] > RESULT_FORMAT_VERSION:
            raise ValueError(
                f"{path} was written by a newer synaptome (result format {manifest['format_version']}); "
                f"upgrade synaptome to read it."
            )
        meta = json.loads(zf.read("result.json"))
        table = pd.read_parquet(io.BytesIO(zf.read("table.parquet")))
        extras = {n: pd.read_parquet(io.BytesIO(zf.read(f"{n}.parquet"))) for n in meta.get("tables", [])}
    cls = _KINDS.get(meta["kind"], Result)
    question = study.question(meta["question"]) if study is not None else None
    return cls(
        meta["question"],
        meta["method"],
        table,
        meta["data_key"],
        dt.datetime.fromisoformat(meta["computed_at"]),
        meta["versions"],
        meta["elapsed"],
        question=question,
        extras=extras,
        timing=meta.get("timing"),
    )


def _parquet(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    return buffer.getvalue()


def _dumps(data: Any) -> bytes:
    return json.dumps(data, indent=2, default=json_default).encode()


def _is_result_file(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as zf:
            return json.loads(zf.read("manifest.json")).get("format") == RESULT_FORMAT
    except (zipfile.BadZipFile, KeyError, ValueError, OSError):
        return False
