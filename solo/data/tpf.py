from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from astropy.wcs import WCS

from solo.config import SoloConfig
from solo.data import bulk
from solo.data.cache import Manifest
from solo.data.guard import DownloadSession, ensure_dir, resolve_guard
from solo.io.atomic import atomic_write_text
from solo.logging import get_logger

log = get_logger(__name__)

__all__ = [
    "TPF_SCRIPT_URL",
    "TpfData",
    "fetch_tpf",
    "parse_tpf_script",
    "read_tpf",
    "remote_bytes",
    "tpf_dir",
    "tpf_file_index",
]

TPF_SCRIPT_URL = (
    "https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{sector}_tp.sh"
)
TPF_SCRIPT_LINE = re.compile(r"-o\s+(\S+_tp\.fits)\s+(\S+)")
TPF_FILE_NAME = re.compile(r"^tess\d+-s(\d{4})-(\d{16})-")
TPF_PRODUCT = "tp"
TPF_BYTES = 50_000_000
SIZE_TIMEOUT_S = (10.0, 20.0)
TPF_INDEX_BYTES = 4_000_000
TPF_AUTHOR = "SPOC"
TWO_MINUTE_CADENCE_S = 120.0
INDEX_COLUMNS = ["tic_id", "sector", "file_name", "url"]
OPTIMAL_APERTURE_BIT = 2
DEFAULT_PIXEL_SCALE_ARCSEC = 21.0
ARCSEC_PER_DEG = 3600.0
DEFAULT_FLUX_COLUMN_NUMBER = 5
MIN_VALID_PIXEL_SCALE_ARCSEC = 1e-3
INDEX_RETRIABLE_ERRORS = (
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.ContentDecodingError,
)
NOT_A_SCRIPT = "response is not a download script"


@dataclass
class TpfData:
    tic_id: int
    sector: int
    camera: int
    ccd: int
    time: np.ndarray
    flux: np.ndarray
    flux_err: np.ndarray
    quality: np.ndarray
    aperture: np.ndarray
    wcs: WCS
    ra_deg: float
    dec_deg: float
    pixel_scale_arcsec: float = DEFAULT_PIXEL_SCALE_ARCSEC
    column0: int = 0
    row0: int = 0


def _tpf_path(cfg: SoloConfig, sector: int) -> Path:
    return cfg.data.root / "cache" / "tpf" / f"s{sector:04d}"


def tpf_dir(cfg: SoloConfig, sector: int) -> Path:
    return ensure_dir(cfg, _tpf_path(cfg, sector))


def parse_tpf_script(text: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for file_name, url in TPF_SCRIPT_LINE.findall(text):
        match = TPF_FILE_NAME.match(file_name)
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
    frame = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    frame["tic_id"] = frame["tic_id"].astype("int64")
    frame["sector"] = frame["sector"].astype("int64")
    return frame.drop_duplicates(["tic_id", "sector"]).reset_index(drop=True)


@contextmanager
def _session_scope(session: requests.Session | None) -> Iterator[requests.Session]:
    if session is not None:
        yield session
        return
    owned = bulk.new_session()
    try:
        yield owned
    finally:
        owned.close()


def _looks_like_script(text: str) -> bool:
    head = text.lstrip()[:256].lower()
    if head.startswith("<") or "<html" in head or "<!doctype" in head:
        return False
    return head.startswith("#!") or TPF_SCRIPT_LINE.search(text) is not None


def _fetch_text(
    session: requests.Session,
    url: str,
    cfg: SoloConfig,
    sleep: Callable[[float], None],
) -> str:
    name = url.rsplit("/", 1)[-1]
    last_error = ""
    for attempt in range(cfg.data.retry_max + 1):
        try:
            response = session.get(url, timeout=bulk.REQUEST_TIMEOUT_S)
        except INDEX_RETRIABLE_ERRORS as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        else:
            if response.status_code not in bulk.RETRIABLE_STATUS:
                try:
                    response.raise_for_status()
                except requests.HTTPError as exc:
                    raise bulk.BulkDownloadError(name, f"HTTP error: {exc}") from exc
                if _looks_like_script(response.text):
                    return response.text
                last_error = NOT_A_SCRIPT
            else:
                last_error = f"HTTP {response.status_code}"
        if attempt < cfg.data.retry_max:
            delay = cfg.data.retry_base_s * 2**attempt
            log.warning(
                "tpf.index_retry", file=name, attempt=attempt + 1, delay_s=delay, error=last_error
            )
            sleep(delay)
    raise bulk.BulkDownloadError(
        name, f"gave up after {cfg.data.retry_max + 1} attempts: {last_error}"
    )


def tpf_file_index(
    sector: int,
    cfg: SoloConfig,
    *,
    session: requests.Session | None = None,
    refresh: bool = False,
    script_url: str | None = None,
    sleep: Callable[[float], None] = time.sleep,
    guard: DownloadSession | None = None,
) -> pd.DataFrame:
    cache_path = bulk.tables_dir(cfg) / f"tesscurl_s{sector:04d}_tp.sh"
    if cache_path.is_file() and not refresh:
        frame = parse_tpf_script(cache_path.read_text(encoding="utf-8"))
        if not frame.empty:
            return frame[frame["sector"] == sector].reset_index(drop=True)
    active_guard = resolve_guard(cfg, guard)
    active_guard.allow(TPF_INDEX_BYTES, what=cache_path.name)
    with _session_scope(session) as active:
        text = _fetch_text(active, script_url or TPF_SCRIPT_URL.format(sector=sector), cfg, sleep)
    active_guard.record(len(text.encode("utf-8")))
    frame = parse_tpf_script(text)
    if frame.empty:
        log.warning("tpf.index_empty", sector=sector)
        return frame
    try:
        atomic_write_text(cache_path, text)
    except OSError as exc:
        log.warning("tpf.index_cache_failed", sector=sector, error=str(exc))
    return frame[frame["sector"] == sector].reset_index(drop=True)


def remote_bytes(session: requests.Session, url: str) -> int | None:
    """The size the server reports for a file, asked for without downloading it.

    A typical pixel file is about 50 MB, but a very bright star's is over 1 GB, so the
    download limit has to be checked against the real size, not the typical one.
    """
    try:
        response = session.head(url, timeout=SIZE_TIMEOUT_S, allow_redirects=True)
        if response.status_code != 200:
            return None
        size = int(response.headers.get("Content-Length", ""))
    except Exception:
        return None
    return size if size > 0 else None


def fetch_tpf(
    tic_id: int,
    sector: int,
    cfg: SoloConfig,
    manifest: Manifest,
    *,
    session: requests.Session | None = None,
    index: pd.DataFrame | None = None,
    sleep: Callable[[float], None] = time.sleep,
    guard: DownloadSession | None = None,
) -> Path:
    existing = manifest.lookup(
        tic_id=int(tic_id),
        sector=int(sector),
        author=TPF_AUTHOR,
        cadence_s=TWO_MINUTE_CADENCE_S,
        product=TPF_PRODUCT,
    )
    if existing is not None:
        return Path(existing.path)
    active_guard = resolve_guard(cfg, guard)
    with _session_scope(session) as active:
        frame = (
            index
            if index is not None
            else tpf_file_index(sector, cfg, session=active, sleep=sleep, guard=active_guard)
        )
        rows = frame[(frame["tic_id"] == int(tic_id)) & (frame["sector"] == int(sector))]
        if rows.empty:
            raise LookupError(f"no 2-minute target pixel file for TIC {tic_id} in sector {sector}")
        row = rows.iloc[0]
        file_name = str(row["file_name"])
        url = str(row["url"])
        destination = _tpf_path(cfg, sector) / file_name
        if not bulk.looks_like_fits(destination):
            expected = remote_bytes(active, url) or TPF_BYTES
            active_guard.allow(expected, what=f"target pixel file TIC {int(tic_id)}")
            tpf_dir(cfg, sector)
            size = bulk.download_file(
                active,
                url,
                destination,
                retry_max=cfg.data.retry_max,
                retry_base_s=cfg.data.retry_base_s,
                sleep=sleep,
            )
            active_guard.record(size)
            log.info(
                "tpf.downloaded", tic_id=int(tic_id), sector=int(sector), mb=round(size / 1e6, 1)
            )
    manifest.register(
        destination,
        source="MAST",
        url=url,
        tic_id=int(tic_id),
        sector=int(sector),
        author=TPF_AUTHOR,
        cadence_s=TWO_MINUTE_CADENCE_S,
        product=TPF_PRODUCT,
        meta={"tpf": True},
    )
    return destination


def _as_float(column: Any) -> np.ndarray:
    if isinstance(column, np.ma.MaskedArray):
        return np.asarray(np.ma.filled(column.astype(np.float64), np.nan), dtype=np.float64)
    return np.array(column, dtype=np.float64)


def _flux_column_number(header: fits.Header) -> int:
    for key in header:
        match = re.fullmatch(r"TTYPE(\d+)", str(key))
        if match is not None and str(header[key]).strip() == "FLUX":
            return int(match.group(1))
    return DEFAULT_FLUX_COLUMN_NUMBER


def _header_float(header: fits.Header, key: str) -> float:
    if key not in header:
        raise ValueError(f"target pixel file header lacks {key}")
    return float(header[key])


def _build_wcs(header: fits.Header, number: int) -> WCS:
    for key in (f"1CTYP{number}", f"2CTYP{number}"):
        if key not in header:
            raise ValueError(f"target pixel file header lacks {key}")
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = [str(header[f"1CTYP{number}"]).strip(), str(header[f"2CTYP{number}"]).strip()]
    wcs.wcs.crpix = [
        _header_float(header, f"1CRPX{number}"),
        _header_float(header, f"2CRPX{number}"),
    ]
    wcs.wcs.crval = [
        _header_float(header, f"1CRVL{number}"),
        _header_float(header, f"2CRVL{number}"),
    ]
    wcs.wcs.cdelt = [
        _header_float(header, f"1CDLT{number}"),
        _header_float(header, f"2CDLT{number}"),
    ]
    wcs.wcs.cunit = [
        str(header.get(f"1CUNI{number}", "deg")).strip(),
        str(header.get(f"2CUNI{number}", "deg")).strip(),
    ]
    wcs.wcs.pc = [
        [float(header.get(f"11PC{number}", 1.0)), float(header.get(f"12PC{number}", 0.0))],
        [float(header.get(f"21PC{number}", 0.0)), float(header.get(f"22PC{number}", 1.0))],
    ]
    wcs.wcs.radesys = str(header.get("RADESYS", "ICRS")).strip()
    return wcs


def _pixel_scale_arcsec(wcs: WCS) -> float:
    determinant = float(np.linalg.det(np.asarray(wcs.pixel_scale_matrix, dtype=np.float64)))
    scale = float(np.sqrt(abs(determinant))) * ARCSEC_PER_DEG
    if np.isfinite(scale) and scale > MIN_VALID_PIXEL_SCALE_ARCSEC:
        return scale
    return DEFAULT_PIXEL_SCALE_ARCSEC


def _target_position(pixels: fits.Header, wcs: WCS) -> tuple[float, float]:
    ra, dec = pixels.get("RA_OBJ"), pixels.get("DEC_OBJ")
    if (
        isinstance(ra, int | float)
        and isinstance(dec, int | float)
        and np.isfinite(ra)
        and np.isfinite(dec)
    ):
        return float(ra), float(dec)
    crval = np.asarray(wcs.wcs.crval, dtype=np.float64)
    return float(crval[0]), float(crval[1])


def read_tpf(path: Path) -> TpfData:
    with fits.open(path, memmap=False) as hdul:
        primary = hdul[0].header
        pixels = hdul["PIXELS"]
        header = pixels.header
        table = pixels.data
        time_btjd = _as_float(table["TIME"])
        flux = _as_float(table["FLUX"])
        flux_err = _as_float(table["FLUX_ERR"])
        quality = np.array(table["QUALITY"], dtype=np.int32)
        aperture_raw = np.array(hdul["APERTURE"].data)
        primary_copy = primary.copy()
        header_copy = header.copy()
    n = int(time_btjd.size)
    aperture = (aperture_raw.astype(np.int64) & OPTIMAL_APERTURE_BIT) > 0
    if aperture.ndim != 2:
        raise ValueError(f"aperture image must be 2-D, got shape {aperture.shape}")
    flux = flux.reshape((n, *aperture.shape))
    flux_err = flux_err.reshape((n, *aperture.shape))
    number = _flux_column_number(header_copy)
    wcs = _build_wcs(header_copy, number)
    ra_deg, dec_deg = _target_position(header_copy, wcs)
    return TpfData(
        tic_id=int(primary_copy.get("TICID", header_copy.get("TICID", 0))),
        sector=int(primary_copy.get("SECTOR", header_copy.get("SECTOR", 0))),
        camera=int(primary_copy.get("CAMERA", header_copy.get("CAMERA", 0))),
        ccd=int(primary_copy.get("CCD", header_copy.get("CCD", 0))),
        time=time_btjd,
        flux=flux,
        flux_err=flux_err,
        quality=quality,
        aperture=aperture,
        wcs=wcs,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        pixel_scale_arcsec=_pixel_scale_arcsec(wcs),
        column0=int(header_copy.get(f"1CRV{number}P", 0)),
        row0=int(header_copy.get(f"2CRV{number}P", 0)),
    )
