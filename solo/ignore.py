"""Optional private skip list: stars this copy of SOLO should never search.

The list lives in a file that git ignores (``ignore_list.local``), so it never
reaches the repository. Looked for, in order:

1. the path in the ``SOLO_IGNORE_LIST`` environment variable,
2. ``ignore_list.local`` in the data folder,
3. ``ignore_list.local`` next to the SOLO code (the repository root).

Format: one TIC number per line. ``#`` starts a comment; blank lines are fine;
a leading ``TIC`` is accepted (``TIC 123456`` or ``123456``). With no file,
nothing is skipped.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

__all__ = ["FILE_NAME", "find_ignore_list", "load_ignore_list"]

FILE_NAME = "ignore_list.local"
_REPO_ROOT = Path(__file__).resolve().parent.parent
_LINE = re.compile(r"^(?:TIC[\s_-]*)?(\d{1,12})$", re.IGNORECASE)


def find_ignore_list(data_root: Path | None = None) -> Path | None:
    env = os.environ.get("SOLO_IGNORE_LIST")
    if env:
        return Path(env).expanduser()
    for folder in (data_root, _REPO_ROOT):
        if folder is not None and (Path(folder) / FILE_NAME).is_file():
            return Path(folder) / FILE_NAME
    return None


def load_ignore_list(data_root: Path | None = None) -> frozenset[int]:
    path = find_ignore_list(data_root)
    if path is None or not path.is_file():
        return frozenset()
    tics: set[int] = set()
    for lineno, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        match = _LINE.match(line)
        if match is None:
            raise ValueError(f"{path}:{lineno}: expected a TIC number, got {raw.strip()!r}")
        tics.add(int(match.group(1)))
    return frozenset(tics)
