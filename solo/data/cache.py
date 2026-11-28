from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from solo.data import get_logger

log = get_logger(__name__)

__all__ = ["DataRootUnavailable", "Manifest", "ManifestEntry", "sha256_file"]

MANIFEST_FILENAME = "manifest.sqlite"

SUBSET_COLUMNS: tuple[str, ...] = (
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
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS manifest (
    path       TEXT PRIMARY KEY,
    sha256     TEXT NOT NULL,
    size       INTEGER NOT NULL,
    url        TEXT,
    source     TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    tic_id     INTEGER,
    sector     INTEGER,
    author     TEXT,
    cadence_s  REAL,
    product    TEXT,
    meta       TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS ix_manifest_product
    ON manifest (tic_id, sector, author, cadence_s, product);
"""

_ROW_COLUMNS = (*SUBSET_COLUMNS, "meta")
_SELECT = "SELECT " + ", ".join(_ROW_COLUMNS) + " FROM manifest"

_CADENCE_TOL_S = 1e-6

_SQLITE_TIMEOUT_S = 30.0
_REGISTER_ATTEMPTS = 4
_REGISTER_RETRY_BASE_S = 0.1
_HASH_ATTEMPTS = 5
_HASH_RETRY_BASE_S = 0.05


class DataRootUnavailable(RuntimeError):
    pass


def _hash_once(path: Path, chunk: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_file(
    path: Path,
    chunk: int = 1 << 20,
    *,
    attempts: int = _HASH_ATTEMPTS,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    attempt = 0
    while True:
        try:
            return _hash_once(path, chunk)
        except PermissionError:
            attempt += 1
            if attempt >= attempts:
                raise
            sleep(_HASH_RETRY_BASE_S * 2 ** (attempt - 1))


def _require_data_root(root: Path) -> None:
    anchor = root.anchor
    if anchor and not Path(anchor).exists():
        raise DataRootUnavailable(
            f"data root {root} is not available: {anchor} does not exist "
            "(is the external drive connected?)"
        )
    try:
        (root / "cache").mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise DataRootUnavailable(f"data root {root} is not available: {exc}") from exc


def _is_busy(exc: sqlite3.OperationalError) -> bool:
    text = str(exc).lower()
    return "locked" in text or "busy" in text


def _norm(path: Path | str) -> str:
    return str(Path(path).expanduser().resolve())


class ManifestEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    sha256: str
    size: int
    url: str | None = None
    source: str
    fetched_at: datetime
    tic_id: int | None = None
    sector: int | None = None
    author: str | None = None
    cadence_s: float | None = None
    product: str | None = Field(default=None, description='"lc" | "tp" | "tesscut" | "catalog"')
    meta: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def _from_row(cls, row: tuple[Any, ...]) -> ManifestEntry:
        d = dict(zip(_ROW_COLUMNS, row, strict=True))
        d["fetched_at"] = datetime.fromisoformat(d["fetched_at"])
        d["meta"] = json.loads(d["meta"]) if d["meta"] else {}
        return cls.model_validate(d)


class Manifest:
    def __init__(self, data_root: Path, *, busy_timeout_s: float = _SQLITE_TIMEOUT_S) -> None:
        self.data_root = Path(data_root)
        self.path = self.data_root / "cache" / MANIFEST_FILENAME
        _require_data_root(self.data_root)
        self._lock = threading.RLock()
        try:
            self._conn: sqlite3.Connection | None = sqlite3.connect(
                str(self.path), check_same_thread=False, timeout=busy_timeout_s
            )
        except sqlite3.OperationalError as exc:
            raise DataRootUnavailable(
                f"data root {self.data_root} is not available: {exc}"
            ) from exc
        with self._lock:
            self._configure(self._conn)
            self._conn.executescript(_SCHEMA)
            self._conn.commit()
        log.debug("manifest.open", path=str(self.path))

    @staticmethod
    def _configure(conn: sqlite3.Connection) -> None:
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
        except sqlite3.OperationalError as exc:
            log.warning("manifest.wal_unavailable", error=str(exc))

    def _raise_if_unavailable(self, exc: sqlite3.Error) -> None:
        if not self.root_available():
            raise DataRootUnavailable(
                f"data root {self.data_root} is not available: {exc}"
            ) from exc

    def root_available(self) -> bool:
        try:
            return self.data_root.is_dir() and self.path.is_file()
        except OSError:
            return False

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError(f"Manifest at {self.path} is closed")
        return self._conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> Manifest:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def lookup(
        self,
        *,
        tic_id: int,
        sector: int,
        author: str,
        cadence_s: float,
        product: str = "lc",
        verify: bool = False,
    ) -> ManifestEntry | None:
        with self._lock:
            try:
                rows = self.conn.execute(
                    _SELECT + " WHERE tic_id = ? AND sector = ? AND author = ? AND product = ?"
                    " AND ABS(cadence_s - ?) < ? ORDER BY fetched_at DESC, path",
                    (int(tic_id), int(sector), author, product, float(cadence_s), _CADENCE_TOL_S),
                ).fetchall()
            except sqlite3.Error as exc:
                self._raise_if_unavailable(exc)
                raise
            for row in rows:
                entry = ManifestEntry._from_row(row)
                p = Path(entry.path)
                if not p.is_file():
                    if not self.root_available():
                        raise DataRootUnavailable(
                            f"data root {self.data_root} is not available; "
                            f"cannot check {entry.path}"
                        )
                    log.warning("manifest.stale_missing", path=entry.path)
                    continue
                actual_size = p.stat().st_size
                if actual_size != entry.size:
                    log.warning(
                        "manifest.stale_size",
                        path=entry.path,
                        registered=entry.size,
                        on_disk=actual_size,
                    )
                    continue
                if verify and sha256_file(p) != entry.sha256:
                    log.warning("manifest.stale_hash", path=entry.path)
                    continue
                return entry
        return None

    def register(
        self,
        path: Path,
        *,
        source: str,
        url: str | None = None,
        tic_id: int | None = None,
        sector: int | None = None,
        author: str | None = None,
        cadence_s: float | None = None,
        product: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> ManifestEntry:
        key = _norm(path)
        p = Path(key)
        if not p.is_file():
            raise FileNotFoundError(f"cannot register missing file {key}")
        entry = ManifestEntry(
            path=key,
            sha256=sha256_file(p),
            size=p.stat().st_size,
            url=url,
            source=source,
            fetched_at=datetime.now(UTC),
            tic_id=None if tic_id is None else int(tic_id),
            sector=None if sector is None else int(sector),
            author=author,
            cadence_s=None if cadence_s is None else float(cadence_s),
            product=product,
            meta=dict(meta or {}),
        )
        self._upsert(entry)
        log.debug(
            "manifest.register",
            path=entry.path,
            source=source,
            tic_id=tic_id,
            sector=sector,
            author=author,
            product=product,
            size=entry.size,
        )
        return entry

    def _upsert(self, entry: ManifestEntry) -> None:
        statement = (
            "INSERT INTO manifest (" + ", ".join(_ROW_COLUMNS) + ")"
            " VALUES (" + ", ".join("?" for _ in _ROW_COLUMNS) + ")"
            " ON CONFLICT(path) DO UPDATE SET "
            + ", ".join(f"{c} = excluded.{c}" for c in _ROW_COLUMNS if c != "path")
        )
        values = (
            entry.path,
            entry.sha256,
            entry.size,
            entry.url,
            entry.source,
            entry.fetched_at.isoformat(),
            entry.tic_id,
            entry.sector,
            entry.author,
            entry.cadence_s,
            entry.product,
            json.dumps(entry.meta, default=str, sort_keys=True),
        )
        attempt = 0
        while True:
            with self._lock:
                try:
                    self.conn.execute(statement, values)
                    self.conn.commit()
                    return
                except sqlite3.OperationalError as exc:
                    self.conn.rollback()
                    attempt += 1
                    if attempt >= _REGISTER_ATTEMPTS or not _is_busy(exc):
                        self._raise_if_unavailable(exc)
                        raise
                    log.warning("manifest.register_retry", path=entry.path, attempt=attempt)
            time.sleep(_REGISTER_RETRY_BASE_S * 2 ** (attempt - 1))

    def get(self, path: Path) -> ManifestEntry | None:
        with self._lock:
            row = self.conn.execute(_SELECT + " WHERE path = ?", (_norm(path),)).fetchone()
        return None if row is None else ManifestEntry._from_row(row)

    def entries(self) -> list[ManifestEntry]:
        with self._lock:
            rows = self.conn.execute(_SELECT + " ORDER BY fetched_at, path").fetchall()
        return [ManifestEntry._from_row(r) for r in rows]

    def subset(self, paths: Iterable[Path]) -> pd.DataFrame:
        records: list[dict[str, Any]] = []
        seen: set[str] = set()
        for p in paths:
            key = _norm(p)
            if key in seen:
                continue
            seen.add(key)
            entry = self.get(Path(key))
            if entry is None:
                log.warning("manifest.subset_unregistered", path=key)
                continue
            records.append(entry.model_dump(exclude={"meta"}))
        return _subset_frame(records)


def _subset_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame.from_records(records, columns=list(SUBSET_COLUMNS))
    df["path"] = df["path"].astype("string")
    df["sha256"] = df["sha256"].astype("string")
    df["size"] = df["size"].astype("int64")
    df["url"] = df["url"].astype("string")
    df["source"] = df["source"].astype("string")
    df["fetched_at"] = pd.to_datetime(df["fetched_at"], utc=True)
    df["tic_id"] = df["tic_id"].astype("Int64")
    df["sector"] = df["sector"].astype("Int64")
    df["author"] = df["author"].astype("string")
    df["cadence_s"] = df["cadence_s"].astype("float64")
    df["product"] = df["product"].astype("string")
    return df
