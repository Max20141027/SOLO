from __future__ import annotations

import functools
import http.client
import threading
import time
import urllib.error
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from solo.config import SoloConfig
from solo.data import get_logger
from solo.data.cache import Manifest, ManifestEntry
from solo.data.guard import DownloadSession, ensure_dir, resolve_guard
from solo.models import ProductAvailability

log = get_logger(__name__)

__all__ = [
    "MastDownloadError",
    "fetch_lightcurve",
    "list_lightcurve_products",
    "mast_download_dir",
]

RETRIABLE_HTTP_STATUS: frozenset[int] = frozenset({429, 500, 502, 503, 504})
LIGHTCURVE_BYTES = 2_000_000

_RETRIABLE_FRAGMENTS: tuple[str, ...] = (
    "429",
    "502",
    "503",
    "504",
    "too many requests",
    "service unavailable",
    "gateway",
    "timed out",
    "timeout",
    "connection reset",
    "connection aborted",
    "temporarily unavailable",
    "remote end closed",
)

_NON_RETRIABLE_OSERRORS: tuple[type[OSError], ...] = (
    FileNotFoundError,
    IsADirectoryError,
    NotADirectoryError,
)

_semaphores: dict[int, threading.BoundedSemaphore] = {}
_semaphores_lock = threading.Lock()


class MastDownloadError(RuntimeError):
    def __init__(
        self,
        tic_id: int,
        sector: int,
        message: str,
        *,
        last_error: BaseException | None = None,
        attempts: int = 0,
    ) -> None:
        self.tic_id = int(tic_id)
        self.sector = int(sector)
        self.last_error = last_error
        self.attempts = attempts
        detail = f"TIC {self.tic_id} sector {self.sector}: {message}"
        if attempts:
            detail += f" (after {attempts} attempt{'s' if attempts != 1 else ''})"
        if last_error is not None:
            detail += f"; last error: {type(last_error).__name__}: {last_error}"
        super().__init__(detail)


def mast_download_dir(cfg: SoloConfig) -> Path:
    return ensure_dir(cfg, cfg.data.root / "cache" / "mast")


def download_semaphore(size: int) -> threading.BoundedSemaphore:
    n = max(1, int(size))
    with _semaphores_lock:
        sem = _semaphores.get(n)
        if sem is None:
            sem = threading.BoundedSemaphore(n)
            _semaphores[n] = sem
        return sem


def _search_lightcurve(**kwargs: Any) -> Any:
    import lightkurve

    return lightkurve.search_lightcurve(**kwargs)


def _table_value(table: Any, column: str, idx: int) -> Any:
    if column not in table.colnames:
        return None
    v = table[column][idx]
    if v is None or getattr(v, "mask", False) is True:
        return None
    import numpy as np

    if v is np.ma.masked:
        return None
    if isinstance(v, np.generic):
        return v.item()
    return v


def list_lightcurve_products(
    tic_id: int,
    *,
    authors: Sequence[str] | None = None,
    cadence_s: int | None = None,
) -> list[ProductAvailability]:
    result = _search_lightcurve(
        target=f"TIC {int(tic_id)}",
        mission="TESS",
        author=tuple(authors) if authors else None,
        exptime=int(cadence_s) if cadence_s is not None else None,
    )
    table = result.table
    products: list[ProductAvailability] = []
    if table is None:
        return products
    for i in range(len(table)):
        sector = _table_value(table, "sequence_number", i)
        author = _table_value(table, "author", i)
        exptime = _table_value(table, "exptime", i)
        if sector is None or author is None or exptime is None:
            log.warning("list_lightcurve_products.skip_row", tic_id=tic_id, row=i)
            continue
        uri = _table_value(table, "dataURI", i) or _table_value(table, "productFilename", i)
        products.append(
            ProductAvailability(
                sector=int(sector),
                author=str(author),
                cadence_s=float(exptime),
                available=True,
                product_uri=None if uri is None else str(uri),
            )
        )
    products.sort(key=lambda p: (p.sector, p.author, p.cadence_s))
    log.info("list_lightcurve_products", tic_id=tic_id, n_products=len(products))
    return products


def _http_status(exc: BaseException) -> int | None:
    resp = getattr(exc, "response", None)
    code = getattr(resp, "status_code", None)
    if code is None:
        code = getattr(exc, "code", None)
    return int(code) if isinstance(code, int) else None


def is_retriable(exc: BaseException) -> bool:
    status = _http_status(exc)
    if status is not None:
        return status in RETRIABLE_HTTP_STATUS
    if isinstance(exc, _NON_RETRIABLE_OSERRORS):
        return False
    if isinstance(exc, OSError | http.client.HTTPException | urllib.error.URLError):
        return True
    try:
        from astroquery.exceptions import RemoteServiceError
        from astroquery.exceptions import TimeoutError as AqTimeoutError

        if isinstance(exc, RemoteServiceError | AqTimeoutError):
            return True
    except ImportError:
        pass
    try:
        from lightkurve.utils import LightkurveError

        if isinstance(exc, LightkurveError):
            return True
    except ImportError:
        pass
    msg = str(exc).lower()
    return any(frag in msg for frag in _RETRIABLE_FRAGMENTS)


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _with_retries(
    fn: Callable[[], Any],
    *,
    tic_id: int,
    sector: int,
    cfg: SoloConfig,
    what: str,
) -> Any:
    sem = download_semaphore(cfg.data.max_concurrent_downloads)
    retry_max = int(cfg.data.retry_max)
    base = float(cfg.data.retry_base_s)
    last_error: BaseException | None = None
    for attempt in range(retry_max + 1):
        try:
            with sem:
                return fn()
        except Exception as exc:
            last_error = exc
            retriable = is_retriable(exc)
            if not retriable or attempt >= retry_max:
                raise MastDownloadError(
                    tic_id,
                    sector,
                    f"{what} failed{'' if retriable else ' with a non-retriable error'}",
                    last_error=exc,
                    attempts=attempt + 1,
                ) from exc
            delay = base * (2**attempt)
            log.warning(
                "mast.retry",
                tic_id=tic_id,
                sector=sector,
                what=what,
                attempt=attempt + 1,
                max_attempts=retry_max + 1,
                delay_s=delay,
                error=f"{type(exc).__name__}: {exc}",
            )
            _sleep(delay)
    raise MastDownloadError(tic_id, sector, f"{what} failed", last_error=last_error)


def _author_matches_filename(author: str, name: str) -> bool:
    lname = name.lower()
    if author.strip().upper() == "SPOC":
        return "hlsp_" not in lname
    return f"hlsp_{author.lower()}_" in lname


def _locate_fits(download_dir: Path, tic_id: int, sector: int, author: str) -> Path | None:
    tic_tag = f"{int(tic_id):016d}"
    sec_tag = f"s{int(sector):04d}"
    candidates = [
        p
        for p in download_dir.rglob("*.fits")
        if tic_tag in p.name
        and sec_tag in p.name.lower()
        and _author_matches_filename(author, p.name)
        and p.is_file()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _fits_path_from_lc(
    lc: Any,
    download_dir: Path,
    tic_id: int,
    sector: int,
    author: str,
    *,
    obs_collection: Any = None,
    obs_id: Any = None,
    product_filename: Any = None,
) -> Path:
    meta = getattr(lc, "meta", None) or {}
    filename = meta.get("FILENAME") if hasattr(meta, "get") else None
    if filename:
        p = Path(str(filename))
        if p.is_file():
            return p.resolve()
        log.warning("mast.filename_missing", filename=str(filename))

    product_dir: Path | None = None
    if obs_collection and obs_id:
        product_dir = download_dir / "mastDownload" / str(obs_collection) / str(obs_id)
        if product_filename:
            expected = product_dir / str(product_filename)
            if expected.is_file():
                return expected.resolve()

    search_dir = product_dir if product_dir is not None and product_dir.is_dir() else None
    if search_dir is None:
        log.warning(
            "mast.locate_fits_unscoped",
            tic_id=tic_id,
            sector=sector,
            author=author,
            reason="obs_collection/obs_id/productFilename unavailable or missing on disk",
        )
        search_dir = download_dir
    located = _locate_fits(search_dir, tic_id, sector, author)
    if located is None:
        raise FileNotFoundError(
            f"lightkurve reported a download for TIC {tic_id} sector {sector} author {author} "
            f"but no matching FITS file exists under {search_dir}"
        )
    return located.resolve()


def _search_and_download(
    tic_id: int,
    sector: int,
    author: str,
    cadence_s: int,
    download_dir: Path,
) -> tuple[Path, dict[str, Any]] | None:
    result = _search_lightcurve(
        target=f"TIC {int(tic_id)}",
        mission="TESS",
        author=author,
        sector=int(sector),
        exptime=int(cadence_s),
    )
    table = result.table
    n = 0 if table is None else len(table)
    if n == 0:
        log.info(
            "mast.no_product", tic_id=tic_id, sector=sector, author=author, cadence_s=cadence_s
        )
        return None
    if n > 1:
        log.warning(
            "mast.multiple_products",
            tic_id=tic_id,
            sector=sector,
            author=author,
            n=n,
            note="downloading the first row",
        )
    lc = result.download(download_dir=str(download_dir), quality_bitmask="none")
    if lc is None:
        return None
    obs_id = _table_value(table, "obs_id", 0)
    obs_collection = _table_value(table, "obs_collection", 0)
    product_filename = _table_value(table, "productFilename", 0)
    path = _fits_path_from_lc(
        lc,
        download_dir,
        tic_id,
        sector,
        author,
        obs_collection=obs_collection,
        obs_id=obs_id,
        product_filename=product_filename,
    )
    meta: dict[str, Any] = {
        "data_uri": _table_value(table, "dataURI", 0),
        "product_filename": product_filename,
        "obs_id": obs_id,
        "obs_collection": obs_collection,
        "description": _table_value(table, "description", 0),
        "exptime_s": _table_value(table, "exptime", 0),
        "search_author": _table_value(table, "author", 0),
        "n_rows_in_search": n,
    }
    return path, meta


def fetch_lightcurve(
    tic_id: int,
    sector: int,
    cfg: SoloConfig,
    manifest: Manifest,
    *,
    author: str | None = None,
    guard: DownloadSession | None = None,
) -> tuple[Path, ManifestEntry]:
    cadence_s = int(cfg.data.cadence_s)
    authors: list[str] = [author] if author else list(cfg.data.author_priority)
    if not authors:
        raise MastDownloadError(tic_id, sector, "no authors to try (data.author_priority is empty)")

    for a in authors:
        hit = manifest.lookup(
            tic_id=tic_id, sector=sector, author=a, cadence_s=float(cadence_s), product="lc"
        )
        if hit is not None:
            log.info("fetch_lightcurve.manifest_hit", tic_id=tic_id, sector=sector, author=a)
            return Path(hit.path), hit

    active_guard = resolve_guard(cfg, guard)
    active_guard.allow(LIGHTCURVE_BYTES, what=f"light curve TIC {int(tic_id)} sector {int(sector)}")
    download_dir = mast_download_dir(cfg)
    for a in authors:
        log.info("fetch_lightcurve.download", tic_id=tic_id, sector=sector, author=a)
        outcome = _with_retries(
            functools.partial(_search_and_download, tic_id, sector, a, cadence_s, download_dir),
            tic_id=tic_id,
            sector=sector,
            cfg=cfg,
            what=f"{a} search/download",
        )
        if outcome is None:
            continue
        path, meta = outcome
        active_guard.record(path.stat().st_size)
        meta["lightkurve_version"] = _lightkurve_version()
        entry = manifest.register(
            path,
            source="MAST",
            url=meta.get("data_uri"),
            tic_id=tic_id,
            sector=sector,
            author=a,
            cadence_s=float(cadence_s),
            product="lc",
            meta=meta,
        )
        log.info(
            "fetch_lightcurve.registered",
            tic_id=tic_id,
            sector=sector,
            author=a,
            path=str(path),
            sha256=entry.sha256[:12],
        )
        return path, entry

    raise MastDownloadError(
        tic_id,
        sector,
        f"no {cadence_s}-s light-curve product on MAST for authors {authors}",
    )


def _lightkurve_version() -> str | None:
    try:
        import lightkurve

        return str(lightkurve.__version__)
    except Exception:
        return None
