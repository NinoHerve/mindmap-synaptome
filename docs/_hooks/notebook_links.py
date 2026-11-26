"""
MkDocs hook: links between tutorials are written for Jupyter and GitHub (`08_questions.ipynb`); on the site
each tutorial is a page (`../08_questions/`), so the links are rewritten in the built HTML.
"""

from __future__ import annotations

import re

_LINK = re.compile(r'href="(?:\./)?(\d\d_[\w-]+)\.ipynb(#[^"]*)?"')


def on_post_page(output: str, page, config) -> str:
    if not page.file.src_uri.startswith("tutorials/"):
        return output
    return _LINK.sub(lambda m: f'href="../{m.group(1)}/{m.group(2) or ""}"', output)
