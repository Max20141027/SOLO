from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest
from solo.io import atomic


def test_atomic_write_creates_parents_and_replaces(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "file.txt"
    atomic.atomic_write_text(target, "first\n")
    atomic.atomic_write_text(target, "second\n")
    assert target.read_bytes() == b"second\n"
    assert list(target.parent.iterdir()) == [target]


def test_text_uses_lf_newlines(tmp_path: Path) -> None:
    target = tmp_path / "t.csv"
    atomic.atomic_write_text(target, "a,b\n1,2\n")
    assert b"\r" not in target.read_bytes()


def test_unique_tmp_paths_differ_and_stay_beside_target(tmp_path: Path) -> None:
    target = tmp_path / "x.csv"
    first, second = atomic.unique_tmp_path(target), atomic.unique_tmp_path(target)
    assert first != second
    assert first.parent == target.parent
    assert first.name.startswith("x.csv.")


def test_replace_with_retry_recovers_from_transient_permission_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = tmp_path / "s", tmp_path / "d"
    src.write_bytes(b"x")
    real = os.replace
    calls = {"n": 0}

    def flaky(a: object, b: object) -> None:
        calls["n"] += 1
        if calls["n"] < 4:
            raise PermissionError("locked")
        real(a, b)  # type: ignore[arg-type]

    delays: list[float] = []
    monkeypatch.setattr(atomic.os, "replace", flaky)
    atomic.replace_with_retry(src, dst, sleep=delays.append)
    assert dst.read_bytes() == b"x"
    assert calls["n"] == 4
    assert delays == [0.05, 0.1, 0.2]


def test_replace_with_retry_gives_up_and_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = tmp_path / "s", tmp_path / "d"
    src.write_bytes(b"x")

    def locked(a: object, b: object) -> None:
        raise PermissionError("locked")

    monkeypatch.setattr(atomic.os, "replace", locked)
    with pytest.raises(PermissionError):
        atomic.replace_with_retry(src, dst, attempts=3, sleep=lambda _: None)


def test_failed_write_leaves_no_temp_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "f.bin"

    def locked(a: object, b: object) -> None:
        raise PermissionError("locked")

    monkeypatch.setattr(atomic.os, "replace", locked)
    monkeypatch.setattr(atomic.time, "sleep", lambda _: None)
    with pytest.raises(PermissionError):
        atomic.atomic_write_bytes(target, b"data")
    assert list(tmp_path.iterdir()) == []


def test_concurrent_writers_never_collide(tmp_path: Path) -> None:
    target = tmp_path / "shared.txt"
    errors: list[BaseException] = []

    def write(i: int) -> None:
        try:
            for _ in range(20):
                atomic.atomic_write_text(target, f"writer {i}\n" * 50)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    lines = set(target.read_text().splitlines())
    assert len(lines) == 1
    assert [p for p in tmp_path.iterdir() if p != target] == []
