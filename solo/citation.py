"""How to cite SOLO.

One place for the reference, so the app, the run records and the saved summaries
all say the same thing. The number is SOLO's DOI at Zenodo for all versions: it
always leads to the newest one.
"""

from __future__ import annotations

import re
from pathlib import Path

import solo

__all__ = ["AUTHOR", "DOI", "DOI_URL", "TITLE", "bibtex", "citation", "release_year"]

AUTHOR = "Maxwell Gergely"
TITLE = "SOLO: Single-transit Orbit Locator for Overlooked planets"
DOI = "10.5281/zenodo.24638536"
DOI_URL = f"https://doi.org/{DOI}"
FIRST_YEAR = 2026


def release_year() -> int:
    """The year this version came out: the date of the newest changelog entry."""
    here = Path(__file__).resolve().parent
    for path in (here / "CHANGELOG.md", here.parent / "CHANGELOG.md"):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        m = re.search(r"^##\s+v?[\w.\-]+\s*\((\d{4})-\d{2}-\d{2}\)", text, re.M)
        if m:
            return int(m.group(1))
    return FIRST_YEAR


def citation(version: str | None = None) -> str:
    """The reference as one line of plain text."""
    v = version or solo.__version__
    return (
        f"Gergely, M. ({release_year()}). {TITLE} (Version {v}) [Computer software]. "
        f"Zenodo. {DOI_URL}"
    )


def bibtex(version: str | None = None) -> str:
    """The same reference for BibTeX."""
    v = version or solo.__version__
    return (
        "@software{gergely_solo,\n"
        "  author    = {Gergely, Maxwell},\n"
        f"  title     = {{{TITLE}}},\n"
        f"  year      = {{{release_year()}}},\n"
        f"  version   = {{{v}}},\n"
        "  publisher = {Zenodo},\n"
        f"  doi       = {{{DOI}}},\n"
        f"  url       = {{{DOI_URL}}}\n"
        "}\n"
    )
