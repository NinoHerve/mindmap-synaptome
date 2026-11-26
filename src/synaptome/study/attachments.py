"""
Attachments: documents that are not data (protocol, consent form template,
code archive, ...), either embedded in the study or referenced by path and
checksum.
"""

from __future__ import annotations

import hashlib
import mimetypes
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Attachment", "Attachments"]

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Attachment:
    """
    One attachment.

    Attributes
    ----------
    name: str
    filename: str
        Original file name.
    sha256: str
    size: int
        Bytes.
    media_type: str | None
    description: str
    path: str | None
        For references: where the file lives (not copied into the study).
    data: bytes | None
        For embedded attachments: the content.
    """

    name: str
    filename: str
    sha256: str
    size: int
    media_type: str | None = None
    description: str = ""
    path: str | None = None
    data: bytes | None = None

    @property
    def embedded(self) -> bool:
        """Whether the file's bytes are stored in the study (else only its path and checksum)."""
        return self.data is not None

    def read_bytes(self) -> bytes:
        """The content: embedded bytes, or the referenced file (checked against its checksum)."""
        if self.data is not None:
            return self.data
        content = Path(self.path).read_bytes()
        if _sha256(content) != self.sha256:
            raise ValueError(f"Attachment {self.name!r}: {self.path} changed since it was attached.")
        return content

    def verify(self) -> bool:
        """For references: True if the file still exists with the same checksum. Always True if embedded."""
        if self.data is not None:
            return True
        path = Path(self.path)
        return path.is_file() and _sha256_file(path) == self.sha256

    def to_dict(self) -> dict:
        """Metadata only (never the embedded bytes)."""
        return {
            "name": self.name,
            "filename": self.filename,
            "sha256": self.sha256,
            "size": self.size,
            "media_type": self.media_type,
            "description": self.description,
            "path": self.path,
            "embedded": self.embedded,
        }


class Attachments:
    """The study's attachments, by name."""

    def __init__(self) -> None:
        self._items: dict[str, Attachment] = {}

    def add(self, name: str, path: str | Path, embed: bool = True, description: str = "") -> Attachment:
        """
        Attaches a file.

        Parameters
        ----------
        name: str
            Letters, digits, '.', '_' and '-'.

        path: str | Path
            The file.

        embed: bool, optional
            Copy the content into the study (default). With False, only the path, size and checksum are
            kept -- for large files that should travel separately.

        description: str, optional
        """
        if not isinstance(name, str) or not _NAME_RE.match(name):
            raise ValueError(f"Invalid attachment name {name!r}: use letters, digits, '.', '_' and '-'.")
        if name in self._items:
            raise ValueError(f"Attachment {name!r} already exists.")
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"No file at {path}.")
        media_type = mimetypes.guess_type(path.name)[0]
        if embed:
            data = path.read_bytes()
            item = Attachment(name, path.name, _sha256(data), len(data), media_type, description, data=data)
        else:
            item = Attachment(
                name,
                path.name,
                _sha256_file(path),
                path.stat().st_size,
                media_type,
                description,
                path=str(path.resolve()),
            )
        self._items[name] = item
        return item

    def _put(self, item: Attachment) -> None:
        self._items[item.name] = item

    def remove(self, name: str) -> None:
        """Removes the attachment `name`."""
        self[name]
        del self._items[name]

    def __getitem__(self, name: str) -> Attachment:
        try:
            return self._items[name]
        except KeyError:
            raise KeyError(f"Unknown attachment {name!r}. Attachments: {list(self._items)}.") from None

    def __contains__(self, name: object) -> bool:
        return name in self._items

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        if not self._items:
            return "Attachments(none)"
        lines = ["Attachments"]
        for a in self._items.values():
            where = "embedded" if a.embedded else f"-> {a.path}"
            lines.append(f"  {a.name}: {a.filename} ({a.size} bytes, {where})")
        return "\n".join(lines)
