from __future__ import annotations

import contextlib
import email.utils
import json
import os
import random
import re
import sqlite3
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from typing import IO, Any

import pandas as pd
import requests

import solo
from solo.config import SoloConfig
from solo.data.cache import DataRootUnavailable, Manifest
from solo.data.guard import (
    DownloadBlocked,
    DownloadSession,
    DriveNotConnected,
    as_drive_error,
    ensure_dir,
    require_drive,
    resolve_guard,
)
from solo.io.atomic import atomic_write_text, replace_with_retry, unique_tmp_path
from solo.logging import get_logger

log = get_logger(__name__)

TARGET_LIST_URL = "https://tess.mit.edu/public/target_lists/2m/all_targets_S{sector:03d}_v1.csv"
BULK_SCRIPT_URL = (
    "https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{sector}_lc.sh"
)
RETRIABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})
FITS_MAGIC = b"SIMPLE"
FITS_BLOCK_BYTES = 2880
MAX_FITS_HDUS = 64
FITS_CARD_BYTES = 80
SCRIPT_LINE = re.compile(r"-o\s+(\S+_lc\.fits)\s+(\S+)")
FILE_NAME = re.compile(r"^tess\d+-s(\d{4})-(\d{16})-")
CHUNK_BYTES = 1 << 16
REQUEST_TIMEOUT_S = (15.0, 120.0)
TWO_MINUTE_CADENCE_S = 120.0
LOCK_FILE_NAME = ".fetch.lock"
FAILURES_FILE_NAME = "failures.json"
PARTIAL_SWEEP_AGE_S = 3600.0
RETRY_AFTER_MAX_S = 300.0
JITTER_FRACTION = 0.25
MAX_CONSECUTIVE_FAILURES = 25
WAIT_POLL_S = 0.5
PROGRESS_WINDOW_S = 300.0
PROGRESS_IDLE_GAP_S = 300.0
LIGHTCURVE_BYTES = 2_000_000
TABLE_BYTES = 4_000_000

_FITS_INT_KEYS = frozenset({b"BITPIX", b"NAXIS", b"PCOUNT", b"GCOUNT"})
_FITS_END_CARD = b"END     "


class BulkDownloadError(RuntimeError):
    def __init__(self, file_name: str, message: str) -> None:
        super().__init__(f"{file_name}: {message}")
        self.file_name = file_name


class RetriesExhausted(BulkDownloadError):
    pass


class SectorNotReleased(BulkDownloadError):
    """NASA's archive has no download list for this sector yet."""

    def __init__(self, sector: int) -> None:
        super().__init__(
            f"sector {sector}",
            f"Sector {sector} isn't released yet: NASA's archive (MAST) has no download list "
            "for it. New sectors usually appear a month or two after TESS observes them, "
            "so try again in a few weeks.",
        )
        self.sector = sector


class RetriableError(Exception):
    def __init__(self, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class _RunAborted(Exception):
    pass


@dataclass
class DownloadSummary:
    total: int = 0
    downloaded: int = 0
    skipped: int = 0
    failed: int = 0
    bytes_downloaded: int = 0
    elapsed_s: float = 0.0
    failures: list[tuple[str, str]] = field(default_factory=list)
    unregistered: int = 0
    unknown_tmag_dropped: int = 0
    failures_path: Path | None = None
    aborted: str | None = None
    drive_error: DriveNotConnected | None = None
    blocked: str | None = None


class RateWindow:
    def __init__(
        self, window_s: float = PROGRESS_WINDOW_S, idle_gap_s: float = PROGRESS_IDLE_GAP_S
    ) -> None:
        self.window_s = window_s
        self.idle_gap_s = idle_gap_s
        self._samples: deque[tuple[float, int, int]] = deque()

    def add(self, t: float, completed: int, nbytes: int) -> None:
        if self._samples and t - self._samples[-1][0] > self.idle_gap_s:
            self._samples.clear()
        self._samples.append((t, completed, nbytes))
        while len(self._samples) > 2 and t - self._samples[1][0] >= self.window_s:
            self._samples.popleft()

    def rates(self) -> tuple[float, float] | None:
        if len(self._samples) < 2:
            return None
        t0, c0, b0 = self._samples[0]
        t1, c1, b1 = self._samples[-1]
        dt = t1 - t0
        if dt <= 0.0:
            return None
        return (c1 - c0) / dt, (b1 - b0) / dt


def new_session() -> requests.Session:
    session = requests.Session()
    session.headers["User-Agent"] = f"solo-tess/{solo.__version__}"
    return session


def tables_dir(cfg: SoloConfig) -> Path:
    return ensure_dir(cfg, cfg.data.root / "cache" / "tables")


def bulk_dir(cfg: SoloConfig, sector: int) -> Path:
    return ensure_dir(cfg, cfg.data.root / "cache" / "bulk" / f"s{sector:04d}")


def _valid_script(text: str) -> bool:
    return text.endswith("\n") and not parse_bulk_script(text).empty


def _valid_target_list(text: str) -> bool:
    if not text.endswith("\n"):
        return False
    try:
        head = pd.read_csv(StringIO(text), comment="#", nrows=1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError):
        return False
    return {"TICID", "Tmag"} <= set(head.columns) and len(head) > 0


def _cached_text(
    url: str,
    path: Path,
    session: requests.Session,
    refresh: bool,
    validate: Callable[[str], bool],
    guard: DownloadSession | None = None,
) -> str:
    if path.is_file() and not refresh:
        try:
            cached = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            log.warning("bulk.cached_table_unreadable", path=str(path), error=str(exc))
        else:
            if validate(cached):
                return cached
            log.warning("bulk.cached_table_invalid", path=str(path))
    if guard is not None:
        guard.allow(TABLE_BYTES, what=path.name)
    response = session.get(url, timeout=REQUEST_TIMEOUT_S)
    response.raise_for_status()
    if guard is not None:
        guard.record(len(response.content))
    text = response.text
    if text and not text.endswith("\n"):
        text += "\n"
    if not validate(text):
        raise BulkDownloadError(path.name, f"unexpected content from {url}; not cached")
    atomic_write_text(path, text)
    return text


def sector_target_list(
    sector: int,
    cfg: SoloConfig,
    *,
    session: requests.Session | None = None,
    refresh: bool = False,
    url: str | None = None,
    guard: DownloadSession | None = None,
) -> pd.DataFrame:
    session = session or new_session()
    text = _cached_text(
        url or TARGET_LIST_URL.format(sector=sector),
        tables_dir(cfg) / f"mit_targets_s{sector:04d}.csv",
        session,
        refresh,
        _valid_target_list,
        resolve_guard(cfg, guard),
    )
    frame = pd.read_csv(StringIO(text), comment="#")
    frame = frame.rename(
        columns={
            "TICID": "tic_id",
            "Camera": "camera",
            "CCD": "ccd",
            "Tmag": "tmag",
            "RA": "ra_deg",
            "Dec": "dec_deg",
        }
    )
    frame["tic_id"] = frame["tic_id"].astype("int64")
    return frame.reset_index(drop=True)


def parse_bulk_script(text: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for file_name, url in SCRIPT_LINE.findall(text):
        match = FILE_NAME.match(file_name)
        if match is None:
            continue
        rows.append(
            {
                "tic_id": int(match.group(2)),
                "sector": int(match.group(1)),
                "file_name": file_name,
                "url": url,
            }
        )
    return pd.DataFrame(rows, columns=["tic_id", "sector", "file_name", "url"])


def _drop_duplicates(frame: pd.DataFrame, column: str, what: str) -> pd.DataFrame:
    duplicated = frame.duplicated(column)
    if not duplicated.any():
        return frame
    log.warning("bulk.duplicate_rows_dropped", what=what, n=int(duplicated.sum()))
    return frame[~duplicated].reset_index(drop=True)


def sector_file_list(
    sector: int,
    cfg: SoloConfig,
    *,
    session: requests.Session | None = None,
    refresh: bool = False,
    script_url: str | None = None,
    target_list_url: str | None = None,
    guard: DownloadSession | None = None,
) -> pd.DataFrame:
    session = session or new_session()
    active_guard = resolve_guard(cfg, guard)
    try:
        text = _cached_text(
            script_url or BULK_SCRIPT_URL.format(sector=sector),
            tables_dir(cfg) / f"tesscurl_s{sector:04d}_lc.sh",
            session,
            refresh,
            _valid_script,
            active_guard,
        )
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code == 404:
            raise SectorNotReleased(sector) from exc
        raise
    files = parse_bulk_script(text)
    files = files[files["sector"] == sector]
    if files.empty:
        raise BulkDownloadError(
            f"sector {sector}", "the bulk script lists no light curves for this sector"
        )
    files = _drop_duplicates(files, "file_name", "script entries")
    targets = sector_target_list(
        sector, cfg, session=session, refresh=refresh, url=target_list_url, guard=active_guard
    )
    targets = _drop_duplicates(targets, "tic_id", "target list rows")
    merged = files.merge(targets, on="tic_id", how="left")
    log.info(
        "bulk.file_list",
        sector=sector,
        n_files=len(merged),
        n_targets=len(targets),
        without_target=int((~files["tic_id"].isin(targets["tic_id"])).sum()),
        targets_without_file=int((~targets["tic_id"].isin(files["tic_id"])).sum()),
    )
    return merged.sort_values(["tmag", "tic_id"], na_position="last").reset_index(drop=True)


def _fits_structure_ok(handle: IO[bytes], size: int) -> bool:
    offset = 0
    n_hdu = 0
    while offset < size:
        handle.seek(offset)
        values: dict[bytes, int] = {}
        header_bytes = 0
        first = True
        found_end = False
        while not found_end:
            block = handle.read(FITS_BLOCK_BYTES)
            if len(block) != FITS_BLOCK_BYTES:
                return False
            header_bytes += FITS_BLOCK_BYTES
            for i in range(0, FITS_BLOCK_BYTES, FITS_CARD_BYTES):
                key = block[i : i + 8]
                if first:
                    first = False
                    if n_hdu == 0:
                        if not key.startswith(FITS_MAGIC) or block[10:30].strip() != b"T":
                            return False
                    elif key != b"XTENSION":
                        return False
                if key == _FITS_END_CARD:
                    found_end = True
                    break
                if block[i + 8 : i + 10] != b"= ":
                    continue
                name = key.rstrip()
                if name in _FITS_INT_KEYS or (name.startswith(b"NAXIS") and name[5:].isdigit()):
                    try:
                        values[name] = int(block[i + 10 : i + FITS_CARD_BYTES].split(b"/")[0])
                    except ValueError:
                        return False
        if b"BITPIX" not in values or b"NAXIS" not in values:
            return False
        count = 1 if values[b"NAXIS"] > 0 else 0
        for axis in range(1, values[b"NAXIS"] + 1):
            extent = values.get(b"NAXIS%d" % axis)
            if extent is None or extent < 0:
                return False
            count *= extent
        gcount = values.get(b"GCOUNT", 1)
        pcount = values.get(b"PCOUNT", 0)
        if gcount < 0 or pcount < 0:
            return False
        data = abs(values[b"BITPIX"]) // 8 * gcount * (pcount + count)
        advance = header_bytes + -(-data // FITS_BLOCK_BYTES) * FITS_BLOCK_BYTES
        if advance <= 0:
            return False
        offset += advance
        n_hdu += 1
        if n_hdu > MAX_FITS_HDUS:
            return False
    return offset == size and n_hdu >= 2


def looks_like_fits(path: Path) -> bool:
    if not path.is_file():
        return False
    size = path.stat().st_size
    if size < 3 * FITS_BLOCK_BYTES or size % FITS_BLOCK_BYTES != 0:
        return False
    try:
        with open(path, "rb") as handle:
            return _fits_structure_ok(handle, size)
    except OSError:
        return False


def _discard(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        log.warning("bulk.cleanup_failed", file=path.name, error=str(exc))


def _retry_after_s(response: requests.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        seconds = (when - datetime.now(UTC)).total_seconds()
    return min(max(seconds, 0.0), RETRY_AFTER_MAX_S)


def _install(partial: Path, destination: Path, written: int) -> None:
    try:
        replace_with_retry(partial, destination)
    except PermissionError:
        if (
            destination.is_file()
            and destination.stat().st_size == written
            and looks_like_fits(destination)
        ):
            log.warning("bulk.replace_skipped", file=destination.name)
            return
        raise


def _download_once(session: requests.Session, url: str, destination: Path) -> int:
    partial = unique_tmp_path(destination.with_name(destination.name + ".part"))
    try:
        with session.get(
            url,
            stream=True,
            timeout=REQUEST_TIMEOUT_S,
            headers={"Accept-Encoding": "identity"},
        ) as response:
            if response.status_code in RETRIABLE_STATUS:
                raise RetriableError(
                    f"HTTP {response.status_code}", retry_after_s=_retry_after_s(response)
                )
            response.raise_for_status()
            expected = response.headers.get("Content-Length")
            written = 0
            with open(partial, "wb") as handle:
                for chunk in response.iter_content(CHUNK_BYTES):
                    handle.write(chunk)
                    written += len(chunk)
                handle.flush()
                os.fsync(handle.fileno())
        if expected is not None and written != int(expected):
            raise RetriableError(f"size mismatch: wrote {written} of {expected}")
        if not looks_like_fits(partial):
            raise RetriableError("response is not a complete FITS file")
        _install(partial, destination, written)
        return written
    except (
        requests.ConnectionError,
        requests.Timeout,
        requests.exceptions.ChunkedEncodingError,
    ) as exc:
        raise RetriableError(f"{type(exc).__name__}: {exc}") from exc
    finally:
        _discard(partial)


def download_file(
    session: requests.Session,
    url: str,
    destination: Path,
    *,
    retry_max: int,
    retry_base_s: float,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    last_error: RetriableError | None = None
    for attempt in range(retry_max + 1):
        try:
            return _download_once(session, url, destination)
        except RetriableError as exc:
            last_error = exc
            if attempt >= retry_max:
                break
            delay = max(retry_base_s * 2**attempt, exc.retry_after_s or 0.0)
            log.warning(
                "bulk.retry",
                file=destination.name,
                attempt=attempt + 1,
                delay_s=delay,
                error=str(exc),
            )
            sleep(delay)
        except requests.HTTPError as exc:
            raise BulkDownloadError(destination.name, f"HTTP error: {exc}") from exc
    raise RetriesExhausted(
        destination.name, f"gave up after {retry_max + 1} attempts: {last_error}"
    )


def _register(manifest: Manifest, row: Any, destination: Path) -> None:
    manifest.register(
        destination,
        source="MAST",
        url=row.url,
        tic_id=int(row.tic_id),
        sector=int(row.sector),
        author="SPOC",
        cadence_s=TWO_MINUTE_CADENCE_S,
        product="lc",
        meta={"bulk": True},
    )


def _register_safely(manifest: Manifest, row: Any, destination: Path) -> bool:
    try:
        _register(manifest, row, destination)
    except (sqlite3.OperationalError, PermissionError) as exc:
        log.error("bulk.unregistered", file=destination.name, error=str(exc))
        return False
    return True


def _lock_handle(handle: IO[bytes]) -> None:
    if sys.platform == "win32":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_handle(handle: IO[bytes]) -> None:
    try:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


@contextmanager
def _sector_lock(directory: Path, sector: int) -> Iterator[None]:
    path = directory / LOCK_FILE_NAME
    with open(path, "a+b") as handle:
        try:
            _lock_handle(handle)
        except OSError as exc:
            raise BulkDownloadError(
                f"sector {sector}",
                f"another fetch for this sector is already running (lock file {path})",
            ) from exc
        try:
            yield
        finally:
            _unlock_handle(handle)


def _sweep_partials(directory: Path) -> None:
    cutoff = time.time() - PARTIAL_SWEEP_AGE_S
    for entry in directory.iterdir():
        name = entry.name
        if not (name.endswith(".part") or (".part." in name and name.endswith(".tmp"))):
            continue
        try:
            if entry.stat().st_mtime < cutoff:
                entry.unlink()
                log.info("bulk.partial_removed", file=name)
        except OSError as exc:
            log.warning("bulk.partial_sweep_failed", file=name, error=str(exc))


def _load_failures(path: Path) -> dict[str, str]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        log.warning("bulk.failures_unreadable", path=str(path), error=str(exc))
        return {}
    entries: dict[str, str] = {}
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()}
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, list | tuple) and len(item) == 2:
                entries[str(item[0])] = str(item[1])
    return entries


def _record_failures(
    directory: Path, succeeded: set[str], failures: list[tuple[str, str]]
) -> Path | None:
    path = directory / FAILURES_FILE_NAME
    merged = _load_failures(path)
    fresh = {name for name, _ in failures}
    for name in list(merged):
        if name in succeeded or (name not in fresh and looks_like_fits(directory / name)):
            del merged[name]
    merged.update(failures)
    try:
        if merged:
            atomic_write_text(path, json.dumps(sorted(merged.items()), indent=1))
            return path
        path.unlink(missing_ok=True)
    except OSError as exc:
        log.error("bulk.failures_not_written", path=str(path), error=str(exc))
        return path if path.exists() else None
    return None


def _progress_fields(
    window: RateWindow, summary: DownloadSummary, completed: int
) -> dict[str, Any]:
    rates = window.rates()
    mb_per_s: float | None = None
    eta_h: float | None = None
    if rates is not None:
        files_per_s, bytes_per_s = rates
        mb_per_s = round(bytes_per_s / 1e6, 2)
        if files_per_s > 0.0:
            eta_h = round((summary.total - completed) / files_per_s / 3600.0, 2)
    return {
        "done": completed,
        "total": summary.total,
        "downloaded": summary.downloaded,
        "skipped": summary.skipped,
        "failed": summary.failed,
        "mb": round(summary.bytes_downloaded / 1e6, 1),
        "mb_per_s": mb_per_s,
        "eta_h": eta_h,
    }


def download_sector(
    sector: int,
    cfg: SoloConfig,
    manifest: Manifest,
    *,
    files: pd.DataFrame | None = None,
    limit: int | None = None,
    tmag_max: float | None = None,
    workers: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
    session_factory: Callable[[], requests.Session] = new_session,
    progress_every: int = 200,
    refresh: bool = False,
    max_consecutive_failures: int | None = MAX_CONSECUTIVE_FAILURES,
    clock: Callable[[], float] = time.monotonic,
    guard: DownloadSession | None = None,
    resume_hint: str | None = None,
) -> DownloadSummary:
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")
    purpose = f"Sector {sector} light curves"
    hint = resume_hint if resume_hint is not None else f"uv run solo fetch --sector {sector}"
    require_drive(cfg, action=f"download {purpose}", resume_hint=hint)
    owned = guard is None
    session = guard or DownloadSession(cfg, purpose, explicit=True, resume_hint=hint)
    with session if owned else contextlib.nullcontext(session):
        directory = bulk_dir(cfg, sector)
        with _sector_lock(directory, sector):
            _sweep_partials(directory)
            frame = (
                files
                if files is not None
                else sector_file_list(sector, cfg, refresh=refresh, guard=session)
            )
            return _download_frame(
                sector,
                cfg,
                manifest,
                frame,
                directory,
                session,
                hint,
                limit=limit,
                tmag_max=tmag_max,
                workers=workers,
                sleep=sleep,
                session_factory=session_factory,
                progress_every=progress_every,
                max_consecutive_failures=max_consecutive_failures,
                clock=clock,
            )


def _count_missing(frame: pd.DataFrame, directory: Path) -> int:
    if "file_name" not in frame.columns:
        return len(frame)
    try:
        with os.scandir(directory) as entries:
            present = {entry.name for entry in entries}
    except OSError:
        return len(frame)
    return sum(1 for name in frame["file_name"] if name not in present)


def _drain_finished(
    pending: dict[Future[tuple[str, int, bool]], tuple[str, str]],
    summary: DownloadSummary,
    succeeded: set[str],
) -> None:
    for future, (name, _) in list(pending.items()):
        if not future.done() or future.cancelled() or future.exception() is not None:
            continue
        status, size, _ = future.result()
        succeeded.add(name)
        if status == "downloaded":
            summary.downloaded += 1
            summary.bytes_downloaded += size
        else:
            summary.skipped += 1
        del pending[future]


def _download_frame(
    sector: int,
    cfg: SoloConfig,
    manifest: Manifest,
    frame: pd.DataFrame,
    directory: Path,
    guard: DownloadSession,
    resume_hint: str,
    *,
    limit: int | None,
    tmag_max: float | None,
    workers: int | None,
    sleep: Callable[[float], None],
    session_factory: Callable[[], requests.Session],
    progress_every: int,
    max_consecutive_failures: int | None,
    clock: Callable[[], float],
) -> DownloadSummary:
    if "file_name" in frame.columns:
        frame = _drop_duplicates(frame, "file_name", "file list rows")
    unknown_tmag = 0
    if tmag_max is not None:
        unknown_tmag = int(frame["tmag"].isna().sum())
        if unknown_tmag:
            log.warning("bulk.tmag_unknown_dropped", n=unknown_tmag, tmag_max=tmag_max)
        frame = frame[frame["tmag"] <= tmag_max]
    if limit is not None:
        frame = frame.head(limit)
    missing = _count_missing(frame, directory)
    guard.expect(missing * LIGHTCURVE_BYTES, missing)
    n_workers = max(
        1, min(workers or cfg.data.max_concurrent_downloads, cfg.data.max_concurrent_downloads)
    )
    local = threading.local()
    stop = threading.Event()

    def session() -> requests.Session:
        if not hasattr(local, "session"):
            local.session = session_factory()
        return local.session

    def pause(delay: float) -> None:
        if stop.is_set():
            raise _RunAborted
        if sleep is time.sleep:
            if stop.wait(delay * (1.0 + JITTER_FRACTION * random.random())):
                raise _RunAborted
        else:
            sleep(delay)

    def process(row: Any) -> tuple[str, int, bool]:
        if stop.is_set():
            raise _RunAborted
        existing = manifest.lookup(
            tic_id=int(row.tic_id),
            sector=int(row.sector),
            author="SPOC",
            cadence_s=TWO_MINUTE_CADENCE_S,
            product="lc",
        )
        if existing is not None:
            return "skipped", 0, True
        destination = directory / row.file_name
        if looks_like_fits(destination):
            return "skipped", 0, _register_safely(manifest, row, destination)
        guard.allow(LIGHTCURVE_BYTES)
        size = download_file(
            session(),
            row.url,
            destination,
            retry_max=cfg.data.retry_max,
            retry_base_s=cfg.data.retry_base_s,
            sleep=pause,
        )
        guard.record(size)
        return "downloaded", size, _register_safely(manifest, row, destination)

    summary = DownloadSummary(total=len(frame), unknown_tmag_dropped=unknown_tmag)
    started = clock()
    window = RateWindow()
    window.add(started, 0, 0)
    iterator = iter(frame.itertuples(index=False))
    pending: dict[Future[tuple[str, int, bool]], tuple[str, str]] = {}
    succeeded: set[str] = set()
    completed = 0
    consecutive = 0
    pool = ThreadPoolExecutor(max_workers=n_workers)

    def halt(error: Exception) -> None:
        if summary.aborted is not None:
            return
        summary.aborted = str(error)
        if isinstance(error, DriveNotConnected):
            summary.drive_error = error
        elif isinstance(error, DownloadBlocked):
            summary.blocked = error.reason
        guard.stopped(error)
        stop.set()
        log.error("bulk.stopped", sector=sector, reason=str(error))

    def top_up() -> None:
        while len(pending) < n_workers * 2:
            row: Any = next(iterator, None)
            if row is None:
                return
            pending[pool.submit(process, row)] = (str(row.file_name), str(row.url))

    try:
        top_up()
        while pending and summary.aborted is None:
            done, _ = wait(pending, timeout=WAIT_POLL_S, return_when=FIRST_COMPLETED)
            for future in done:
                name, url = pending.pop(future)
                completed += 1
                try:
                    status, size, registered = future.result()
                except (DriveNotConnected, DownloadBlocked) as exc:
                    halt(exc)
                    continue
                except DataRootUnavailable as exc:
                    converted = as_drive_error(
                        cfg,
                        exc,
                        action=f"download Sector {sector} light curves",
                        resume_hint=resume_hint,
                    )
                    if converted is None:
                        raise
                    halt(converted)
                    continue
                except _RunAborted:
                    continue
                except Exception as exc:
                    summary.failed += 1
                    summary.failures.append((name, f"{type(exc).__name__}: {exc}"))
                    log.error("bulk.failed", file=name, url=url, error=str(exc))
                    consecutive = consecutive + 1 if isinstance(exc, RetriesExhausted) else 0
                else:
                    consecutive = 0
                    succeeded.add(name)
                    if status == "downloaded":
                        summary.downloaded += 1
                        summary.bytes_downloaded += size
                    else:
                        summary.skipped += 1
                    if not registered:
                        summary.unregistered += 1
                window.add(clock(), completed, summary.bytes_downloaded)
                if progress_every and completed % progress_every == 0:
                    log.info("bulk.progress", **_progress_fields(window, summary, completed))
                if (
                    max_consecutive_failures is not None
                    and consecutive >= max_consecutive_failures
                    and summary.aborted is None
                ):
                    summary.aborted = (
                        f"aborted after {consecutive} consecutive files exhausted their retries; "
                        "the archive or the network looks unavailable"
                    )
                    log.error("bulk.aborted", consecutive=consecutive)
            if summary.aborted is None:
                top_up()
    except KeyboardInterrupt:
        stop.set()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
        if summary.drive_error is not None or summary.blocked is not None:
            _drain_finished(pending, summary, succeeded)
        summary.elapsed_s = clock() - started
        summary.failures_path = _record_failures(directory, succeeded, summary.failures)
    log.info(
        "bulk.done",
        total=summary.total,
        downloaded=summary.downloaded,
        skipped=summary.skipped,
        failed=summary.failed,
        unregistered=summary.unregistered,
        elapsed_s=round(summary.elapsed_s, 1),
    )
    return summary
