from __future__ import annotations

from pathlib import Path

import pytest
from solo.ignore import FILE_NAME, find_ignore_list, load_ignore_list


def test_no_file_means_nothing_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SOLO_IGNORE_LIST", raising=False)
    monkeypatch.setattr("solo.ignore._REPO_ROOT", tmp_path / "repo")
    assert find_ignore_list(tmp_path) is None
    assert load_ignore_list(tmp_path) == frozenset()


def test_reads_numbers_comments_and_tic_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SOLO_IGNORE_LIST", raising=False)
    (tmp_path / FILE_NAME).write_text("# mine\n123\n\nTIC 456  # note\ntic_789\n", encoding="utf-8")
    assert load_ignore_list(tmp_path) == frozenset({123, 456, 789})


def test_env_variable_wins_and_bad_lines_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = tmp_path / "other.txt"
    other.write_text("42\nnot a star\n", encoding="utf-8")
    monkeypatch.setenv("SOLO_IGNORE_LIST", str(other))
    assert find_ignore_list(tmp_path) == other
    with pytest.raises(ValueError, match=r"other\.txt:2"):
        load_ignore_list(tmp_path)


def test_gitignore_covers_the_file() -> None:
    text = (Path(__file__).resolve().parents[2] / ".gitignore").read_text(encoding="utf-8")
    assert FILE_NAME in text.splitlines()
