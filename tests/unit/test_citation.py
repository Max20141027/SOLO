from __future__ import annotations

import re
from pathlib import Path

from solo.citation import DOI, DOI_URL, TITLE, bibtex, citation, release_year

REPO = Path(__file__).resolve().parents[2]


def test_the_reference_names_the_version_the_year_and_the_doi() -> None:
    text = citation("1.2.3")
    assert text.startswith(f"Gergely, M. ({release_year()}). {TITLE} (Version 1.2.3)")
    assert text.endswith(f"Zenodo. {DOI_URL}")
    assert "\n" not in text


def test_the_year_is_the_year_of_the_newest_changelog_entry() -> None:
    newest = re.search(
        r"^## \S+ \((\d{4})-", (REPO / "CHANGELOG.md").read_text(encoding="utf-8"), re.M
    )
    assert newest is not None
    assert release_year() == int(newest.group(1))


def test_bibtex_carries_the_same_facts() -> None:
    entry = bibtex("1.2.3")
    assert entry.startswith("@software{") and entry.rstrip().endswith("}")
    for part in (
        TITLE,
        "version   = {1.2.3}",
        f"doi       = {{{DOI}}}",
        DOI_URL,
        "Gergely, Maxwell",
    ):
        assert part in entry


def test_the_readme_and_the_citation_file_give_the_same_doi() -> None:
    # Three places name the DOI; a typo in one would send people to a dead page.
    assert DOI in (REPO / "README.md").read_text(encoding="utf-8")
    assert f"doi: {DOI}" in (REPO / "CITATION.cff").read_text(encoding="utf-8")
