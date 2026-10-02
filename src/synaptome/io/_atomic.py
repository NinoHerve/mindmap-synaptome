"""
Crash-safe file writing.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable
from pathlib import Path


def atomic_replace(path: str | Path, write_func: Callable[[Path], None]) -> None:
    """
    Writes `path` atomically: `write_func(tmp_path)` writes the full content
    to a temporary sibling file, which then replaces `path` via `os.replace`
    (atomic on POSIX and Windows).

    `path` is therefore always either its previous complete content or the
    new complete content -- never a truncated file -- even if the process is
    killed mid-write. The temporary file is removed if `write_func` fails.

    !!! note "Technical details"
        The temporary name only *prefixes* `path.name` with a unique token,
        so writers that check or auto-append a suffix (e.g. `np.savez`
        appending ".npz") still produce exactly the temporary path given.

    Parameters
    ----------
    path: str | Path
        Final destination.

    write_func: callable
        Called once with the temporary path; must write the complete file there.
    """
    path = Path(path)
    tmp_path = path.with_name(f".tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}-{path.name}")
    try:
        write_func(tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
