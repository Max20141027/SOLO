from __future__ import annotations

import hashlib
import os
import sqlite3
import subprocess
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from solo.data import cache
from solo.data.cache import SUBSET_COLUMNS, Manifest, ManifestEntry, sha256_file

TIC = 261136679


def _write(path: Path, content: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


@pytest.fixture
def manifest(tmp_path: Path):
    m = Manifest(tmp_path / "root")
    yield m
    m.close()


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    content = rng.bytes(3 * (1 << 20) + 17)
    p = _write(tmp_path / "blob.bin", content)
    assert sha256_file(p) == hashlib.sha256(content).hexdigest()
    assert sha256_file(p, chunk=1000) == hashlib.sha256(content).hexdigest()


def test_manifest_creates_sqlite_under_cache(tmp_path: Path) -> None:
    m = Manifest(tmp_path / "root")
    try:
        assert m.path == tmp_path / "root" / "cache" / "manifest.sqlite"
        assert m.path.is_file()
        assert m.entries() == []
    finally:
        m.close()


def test_register_and_get(manifest: Manifest, tmp_path: Path) -> None:
    p = _write(tmp_path / "root" / "cache" / "mast" / "a_lc.fits", b"SIMPLE  = T" * 100)
    before = datetime.now(UTC)
    e = manifest.register(
        p,
        source="MAST",
        url="mast:TESS/product/a_lc.fits",
        tic_id=TIC,
        sector=1,
        author="SPOC",
        cadence_s=120,
        product="lc",
        meta={"obs_id": "x", "nested": {"k": [1, 2]}},
    )
    assert isinstance(e, ManifestEntry)
    assert e.path == str(p.resolve())
    assert e.size == p.stat().st_size
    assert e.sha256 == sha256_file(p)
    assert e.source == "MAST"
    assert e.tic_id == TIC and e.sector == 1 and e.author == "SPOC" and e.cadence_s == 120.0
    assert e.product == "lc"
    assert e.fetched_at.tzinfo is not None and e.fetched_at >= before
    assert e.meta == {"obs_id": "x", "nested": {"k": [1, 2]}}

    g = manifest.get(p)
    assert g == e
    assert manifest.get(tmp_path / "root" / "cache" / ".." / "cache" / "mast" / "a_lc.fits") == e
    assert manifest.get(tmp_path / "nope.fits") is None
    assert manifest.entries() == [e]


def test_lookup_hit_and_miss(manifest: Manifest, tmp_path: Path) -> None:
    p = _write(tmp_path / "a_lc.fits", b"x" * 10)
    e = manifest.register(
        p, source="MAST", tic_id=TIC, sector=1, author="SPOC", cadence_s=120, product="lc"
    )
    assert manifest.lookup(tic_id=TIC, sector=1, author="SPOC", cadence_s=120) == e
    assert manifest.lookup(tic_id=TIC, sector=1, author="SPOC", cadence_s=120.0000001) == e
    assert manifest.lookup(tic_id=TIC, sector=2, author="SPOC", cadence_s=120) is None
    assert manifest.lookup(tic_id=TIC, sector=1, author="QLP", cadence_s=120) is None
    assert manifest.lookup(tic_id=TIC, sector=1, author="SPOC", cadence_s=20) is None
    assert (
        manifest.lookup(tic_id=TIC, sector=1, author="SPOC", cadence_s=120, product="tpf") is None
    )
    assert manifest.lookup(tic_id=TIC + 1, sector=1, author="SPOC", cadence_s=120) is None


def test_register_existing_path_updates_row(manifest: Manifest, tmp_path: Path) -> None:
    p = _write(tmp_path / "a_lc.fits", b"version one")
    e1 = manifest.register(
        p, source="MAST", tic_id=TIC, sector=1, author="SPOC", cadence_s=120, product="lc"
    )
    _write(p, b"version two, longer")
    e2 = manifest.register(
        p, source="MAST", url="u2", tic_id=TIC, sector=1, author="SPOC", cadence_s=120, product="lc"
    )
    assert e2.sha256 != e1.sha256
    assert e2.size == len(b"version two, longer")
    assert e2.url == "u2"
    assert len(manifest.entries()) == 1
    assert manifest.get(p) == e2
    assert manifest.lookup(tic_id=TIC, sector=1, author="SPOC", cadence_s=120) == e2


def test_register_missing_file_raises(manifest: Manifest, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        manifest.register(tmp_path / "ghost.fits", source="MAST")


def test_lookup_keeps_the_row_when_the_file_is_missing(manifest: Manifest, tmp_path: Path) -> None:
    p = _write(tmp_path / "a_lc.fits", b"x" * 10)
    registered = manifest.register(
        p, source="MAST", tic_id=TIC, sector=1, author="SPOC", cadence_s=120, product="lc"
    )
    p.unlink()
    assert manifest.lookup(tic_id=TIC, sector=1, author="SPOC", cadence_s=120) is None
    assert manifest.entries() == [registered]
    assert manifest.get(p) == registered
    _write(p, b"x" * 10)
    assert manifest.lookup(tic_id=TIC, sector=1, author="SPOC", cadence_s=120) == registered


def test_lookup_keeps_the_row_when_the_size_changed(manifest: Manifest, tmp_path: Path) -> None:
    p = _write(tmp_path / "a_lc.fits", b"x" * 10)
    registered = manifest.register(
        p, source="MAST", tic_id=TIC, sector=1, author="SPOC", cadence_s=120, product="lc"
    )
    _write(p, b"truncated")
    assert manifest.lookup(tic_id=TIC, sector=1, author="SPOC", cadence_s=120) is None
    assert manifest.entries() == [registered]
    _write(p, b"x" * 10)
    assert manifest.lookup(tic_id=TIC, sector=1, author="SPOC", cadence_s=120) == registered


def test_stale_rows_are_reported_in_the_log(
    manifest: Manifest, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    gone = _write(tmp_path / "gone_lc.fits", b"x" * 10)
    short = _write(tmp_path / "short_lc.fits", b"y" * 10)
    manifest.register(
        gone, source="MAST", tic_id=TIC, sector=1, author="SPOC", cadence_s=120, product="lc"
    )
    manifest.register(
        short, source="MAST", tic_id=TIC, sector=2, author="SPOC", cadence_s=120, product="lc"
    )
    gone.unlink()
    _write(short, b"y")
    with caplog.at_level("WARNING"):
        manifest.lookup(tic_id=TIC, sector=1, author="SPOC", cadence_s=120)
        manifest.lookup(tic_id=TIC, sector=2, author="SPOC", cadence_s=120)
    assert "manifest.stale_missing" in caplog.text
    assert "manifest.stale_size" in caplog.text


def test_lookup_with_verify_detects_same_size_corruption(
    manifest: Manifest, tmp_path: Path
) -> None:
    p = _write(tmp_path / "a_lc.fits", b"a" * 10)
    manifest.register(
        p, source="MAST", tic_id=TIC, sector=1, author="SPOC", cadence_s=120, product="lc"
    )
    _write(p, b"b" * 10)
    assert manifest.lookup(tic_id=TIC, sector=1, author="SPOC", cadence_s=120) is not None
    assert manifest.lookup(tic_id=TIC, sector=1, author="SPOC", cadence_s=120, verify=True) is None
    assert len(manifest.entries()) == 1
    _write(p, b"a" * 10)
    assert (
        manifest.lookup(tic_id=TIC, sector=1, author="SPOC", cadence_s=120, verify=True) is not None
    )


def test_moving_the_data_root_does_not_purge_the_manifest(tmp_path: Path) -> None:
    root = tmp_path / "before"
    manifest = Manifest(root)
    registered = [
        manifest.register(
            _write(root / "cache" / "bulk" / f"f{i}_lc.fits", bytes([i]) * (50 + i)),
            source="MAST",
            tic_id=TIC + i,
            sector=2,
            author="SPOC",
            cadence_s=120,
            product="lc",
        )
        for i in range(5)
    ]
    manifest.close()
    moved = tmp_path / "after"
    os.rename(root, moved)
    reopened = Manifest(moved)
    try:
        for i in range(5):
            assert reopened.lookup(tic_id=TIC + i, sector=2, author="SPOC", cadence_s=120) is None
        assert reopened.entries() == registered
    finally:
        reopened.close()
    os.rename(moved, root)
    back = Manifest(root)
    try:
        for i in range(5):
            hit = back.lookup(tic_id=TIC + i, sector=2, author="SPOC", cadence_s=120)
            assert hit == registered[i]
    finally:
        back.close()


def test_data_root_below_a_regular_file_is_reported_as_unavailable(tmp_path: Path) -> None:
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(cache.DataRootUnavailable, match="not_a_directory"):
        Manifest(blocker / "solo_data")
    assert issubclass(cache.DataRootUnavailable, RuntimeError)
    assert "DataRootUnavailable" in cache.__all__


@pytest.mark.skipif(sys.platform != "win32", reason="drive letters exist only on Windows")
def test_missing_drive_is_reported_as_unavailable() -> None:
    free = [c for c in "ZYXWVUTSRQPONMLKJIHGFED" if not Path(f"{c}:\\").exists()]
    assert free
    with pytest.raises(cache.DataRootUnavailable, match=free[0]):
        Manifest(Path(f"{free[0]}:\\SOLO_data"))


def test_lookup_raises_instead_of_purging_when_the_root_vanishes_mid_run(
    manifest: Manifest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = _write(tmp_path / "a_lc.fits", b"x" * 10)
    registered = manifest.register(
        p, source="MAST", tic_id=TIC, sector=1, author="SPOC", cadence_s=120, product="lc"
    )
    assert manifest.root_available()
    with monkeypatch.context() as patch:
        patch.setattr(Manifest, "root_available", lambda self: False)
        assert manifest.lookup(tic_id=TIC, sector=1, author="SPOC", cadence_s=120) == registered
        p.unlink()
        with pytest.raises(cache.DataRootUnavailable):
            manifest.lookup(tic_id=TIC, sector=1, author="SPOC", cadence_s=120)
    assert manifest.entries() == [registered]


def test_database_errors_on_a_vanished_root_are_reported_as_unavailable(
    manifest: Manifest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Broken:
        def execute(self, *args: object, **kwargs: object) -> None:
            raise sqlite3.OperationalError("disk I/O error")

        def rollback(self) -> None:
            return None

    p = _write(tmp_path / "a_lc.fits", b"x" * 10)
    real = manifest._conn
    manifest._conn = Broken()  # type: ignore[assignment]
    try:
        with monkeypatch.context() as patch:
            patch.setattr(Manifest, "root_available", lambda self: False)
            with pytest.raises(cache.DataRootUnavailable, match="disk I/O"):
                manifest.lookup(tic_id=TIC, sector=1, author="SPOC", cadence_s=120)
            with pytest.raises(cache.DataRootUnavailable, match="disk I/O"):
                manifest.register(p, source="MAST", tic_id=TIC, sector=1, author="SPOC")
        with pytest.raises(sqlite3.OperationalError, match="disk I/O"):
            manifest.lookup(tic_id=TIC, sector=1, author="SPOC", cadence_s=120)
    finally:
        manifest._conn = real


def test_lookup_returns_newest_when_two_files_match(manifest: Manifest, tmp_path: Path) -> None:
    p1 = _write(tmp_path / "old_lc.fits", b"old")
    p2 = _write(tmp_path / "new_lc.fits", b"new")
    manifest.register(
        p1, source="MAST", tic_id=TIC, sector=1, author="SPOC", cadence_s=120, product="lc"
    )
    e2 = manifest.register(
        p2, source="MAST", tic_id=TIC, sector=1, author="SPOC", cadence_s=120, product="lc"
    )
    manifest.conn.execute(
        "UPDATE manifest SET fetched_at = ? WHERE path = ?", ("2099-01-01T00:00:00+00:00", e2.path)
    )
    manifest.conn.commit()
    hit = manifest.lookup(tic_id=TIC, sector=1, author="SPOC", cadence_s=120)
    assert hit is not None and hit.path == e2.path
    p2.unlink()
    hit = manifest.lookup(tic_id=TIC, sector=1, author="SPOC", cadence_s=120)
    assert hit is not None and hit.path == str(p1.resolve())
    assert {e.path for e in manifest.entries()} == {str(p1.resolve()), str(p2.resolve())}


def test_subset_frame_columns_order_and_dtypes(manifest: Manifest, tmp_path: Path) -> None:
    p1 = _write(tmp_path / "s1_lc.fits", b"1")
    p2 = _write(tmp_path / "s2_lc.fits", b"22")
    p3 = _write(tmp_path / "tic.json", b'{"ID": 1}')
    e1 = manifest.register(
        p1,
        source="MAST",
        url="u1",
        tic_id=TIC,
        sector=1,
        author="SPOC",
        cadence_s=120,
        product="lc",
    )
    e2 = manifest.register(
        p2, source="MAST", tic_id=TIC, sector=2, author="SPOC", cadence_s=120, product="lc"
    )
    e3 = manifest.register(p3, source="MAST-TIC", product="catalog")
    df = manifest.subset([p2, p1, p3, p2, tmp_path / "unregistered.fits"])
    assert list(df.columns) == list(SUBSET_COLUMNS)
    assert list(df.columns) == [
        "path",
        "sha256",
        "size",
        "url",
        "source",
        "fetched_at",
        "tic_id",
        "sector",
        "author",
        "cadence_s",
        "product",
    ]
    assert df["path"].tolist() == [e2.path, e1.path, e3.path]
    assert df["sha256"].tolist() == [e2.sha256, e1.sha256, e3.sha256]
    assert df["size"].tolist() == [2, 1, len(b'{"ID": 1}')]
    assert df["url"].tolist()[1] == "u1" and pd.isna(df["url"].iloc[0])
    assert df["tic_id"].tolist()[:2] == [TIC, TIC] and pd.isna(df["tic_id"].iloc[2])
    assert df["sector"].tolist()[:2] == [2, 1]
    assert df["product"].tolist() == ["lc", "lc", "catalog"]
    assert (
        str(df["fetched_at"].dtype).startswith("datetime64") and df["fetched_at"].dt.tz is not None
    )
    assert df["cadence_s"].dtype == np.float64 and np.isnan(df["cadence_s"].iloc[2])
    out = tmp_path / "manifest_subset.parquet"
    df.to_parquet(out, index=False)
    back = pd.read_parquet(out)
    assert list(back.columns) == list(SUBSET_COLUMNS)
    assert back["sha256"].tolist() == df["sha256"].tolist()


def test_subset_empty_has_columns(manifest: Manifest, tmp_path: Path) -> None:
    df = manifest.subset([])
    assert list(df.columns) == list(SUBSET_COLUMNS)
    assert len(df) == 0
    df.to_parquet(tmp_path / "empty.parquet", index=False)


def test_entries_and_close(tmp_path: Path) -> None:
    m = Manifest(tmp_path / "root")
    p = _write(tmp_path / "a.fits", b"a")
    with m:
        m.register(p, source="MAST")
        assert len(m.entries()) == 1
    with pytest.raises(RuntimeError):
        m.entries()
    m2 = Manifest(tmp_path / "root")
    try:
        assert [e.path for e in m2.entries()] == [str(p.resolve())]
    finally:
        m2.close()


def test_concurrent_registration_from_threads(manifest: Manifest, tmp_path: Path) -> None:
    paths = [_write(tmp_path / f"f{i}_lc.fits", bytes([i]) * (i + 1)) for i in range(16)]
    errors: list[BaseException] = []

    def work(i: int) -> None:
        try:
            manifest.register(
                paths[i],
                source="MAST",
                tic_id=TIC,
                sector=i,
                author="SPOC",
                cadence_s=120,
                product="lc",
            )
            manifest.lookup(tic_id=TIC, sector=i, author="SPOC", cadence_s=120)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(manifest.entries()) == 16
    assert {e.sector for e in manifest.entries()} == set(range(16))


def test_manifest_uses_write_ahead_logging(manifest: Manifest) -> None:
    mode = manifest.conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert str(mode).lower() == "wal"


def test_register_waits_out_a_lock_held_by_another_connection(tmp_path: Path) -> None:
    root = tmp_path / "root"
    manifest = Manifest(root, busy_timeout_s=0.05)
    p = _write(tmp_path / "a_lc.fits", b"x" * 10)
    other = sqlite3.connect(str(manifest.path), isolation_level=None, check_same_thread=False)
    other.execute("BEGIN EXCLUSIVE")
    timer = threading.Timer(0.4, lambda: other.execute("COMMIT"))
    timer.start()
    try:
        entry = manifest.register(p, source="MAST", tic_id=TIC, sector=1, author="SPOC")
    finally:
        timer.join()
        other.close()
        manifest.close()
    assert entry.size == 10
    check = Manifest(root)
    try:
        assert [e.path for e in check.entries()] == [entry.path]
    finally:
        check.close()


def test_register_gives_up_when_the_lock_never_clears(tmp_path: Path) -> None:
    manifest = Manifest(tmp_path / "root", busy_timeout_s=0.01)
    p = _write(tmp_path / "a_lc.fits", b"x" * 10)
    other = sqlite3.connect(str(manifest.path), isolation_level=None)
    other.execute("BEGIN EXCLUSIVE")
    try:
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            manifest.register(p, source="MAST")
    finally:
        other.execute("ROLLBACK")
        other.close()
        manifest.close()


def test_sha256_file_retries_a_transient_sharing_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = _write(tmp_path / "blob.bin", b"payload" * 100)
    real_open = open
    calls = {"n": 0}

    def flaky(*args, **kwargs):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError(13, "in use by another process")
        return real_open(*args, **kwargs)

    monkeypatch.setattr(cache, "open", flaky, raising=False)
    delays: list[float] = []
    assert sha256_file(p, sleep=delays.append) == hashlib.sha256(b"payload" * 100).hexdigest()
    assert calls["n"] == 3 and len(delays) == 2


def test_sha256_file_gives_up_after_the_retry_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = _write(tmp_path / "blob.bin", b"payload")

    def locked(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise PermissionError(13, "in use by another process")

    monkeypatch.setattr(cache, "open", locked, raising=False)
    with pytest.raises(PermissionError):
        sha256_file(p, attempts=3, sleep=lambda _: None)


def test_register_survives_a_transient_hash_failure(
    manifest: Manifest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = _write(tmp_path / "a_lc.fits", b"x" * 10)
    real_open = open
    calls = {"n": 0}

    def flaky(*args, **kwargs):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError(13, "in use by another process")
        return real_open(*args, **kwargs)

    monkeypatch.setattr(cache, "open", flaky, raising=False)
    entry = manifest.register(p, source="MAST", tic_id=TIC, sector=1, author="SPOC")
    assert entry.sha256 == hashlib.sha256(b"x" * 10).hexdigest()


def test_separate_connections_register_the_same_and_different_paths(tmp_path: Path) -> None:
    root = tmp_path / "root"
    paths = [_write(tmp_path / f"f{i}_lc.fits", bytes([i]) * (i + 1)) for i in range(20)]
    errors: list[BaseException] = []

    def work(worker: int) -> None:
        local = Manifest(root)
        try:
            for i, path in enumerate(paths):
                local.register(
                    path, source="MAST", tic_id=TIC, sector=i, author="SPOC", cadence_s=120
                )
                local.lookup(tic_id=TIC, sector=(i + worker) % 20, author="SPOC", cadence_s=120)
        except BaseException as exc:
            errors.append(exc)
        finally:
            local.close()

    threads = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    check = Manifest(root)
    try:
        assert len(check.entries()) == 20
    finally:
        check.close()


_CHILD = """
import sys
from pathlib import Path
from solo.data.cache import Manifest

root, directory, tag = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
manifest = Manifest(root)
for i in range(30):
    path = directory / f"{tag}_{i}_lc.fits"
    path.write_bytes(bytes([i]) * (i + 1))
    manifest.register(path, source="MAST", tic_id=i, sector=int(tag), author="SPOC", cadence_s=120)
    manifest.lookup(tic_id=i, sector=int(tag), author="SPOC", cadence_s=120)
manifest.close()
"""


def test_separate_processes_register_into_one_manifest(tmp_path: Path) -> None:
    root = tmp_path / "root"
    directory = tmp_path / "files"
    directory.mkdir()
    repo = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=str(repo))
    children = [
        subprocess.Popen(
            [sys.executable, "-c", _CHILD, str(root), str(directory), tag],
            env=env,
            stderr=subprocess.PIPE,
        )
        for tag in ("1", "2", "3")
    ]
    local = Manifest(root)
    for i in range(30):
        path = _write(directory / f"0_{i}_lc.fits", bytes([i]) * (i + 1))
        local.register(path, source="MAST", tic_id=i, sector=0, author="SPOC", cadence_s=120)
    for child in children:
        _, err = child.communicate(timeout=120)
        assert child.returncode == 0, err.decode()
    try:
        assert len(local.entries()) == 120
        assert {e.sector for e in local.entries()} == {0, 1, 2, 3}
    finally:
        local.close()
