from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from solo.config import SoloConfig
from solo.data.bulk import (
    REQUEST_TIMEOUT_S,
    RETRIABLE_STATUS,
    TABLE_BYTES,
    new_session,
    tables_dir,
)
from solo.data.guard import DownloadBlocked, DownloadSession, resolve_guard
from solo.io.atomic import atomic_write_text
from solo.logging import get_logger

log = get_logger(__name__)

__all__ = [
    "BJD_OFFSET",
    "CTOI_SCHEMA",
    "EB_SCHEMA",
    "NEA_SCHEMA",
    "TCE_SCHEMA",
    "TOI_SCHEMA",
    "KnownSources",
    "TableError",
    "TableSnapshot",
    "TceFile",
    "TceFileInfo",
    "btjd_from_bjd",
    "ctoi_table",
    "dedupe_tces",
    "empty_table",
    "fetch_text",
    "known_sources",
    "nea_table",
    "normalize_ctoi",
    "normalize_nea",
    "normalize_spoc_tce",
    "normalize_tess_eb",
    "normalize_toi",
    "read_csv_text",
    "spoc_tce_file_name",
    "spoc_tce_files",
    "spoc_tce_files_needed",
    "spoc_tce_table",
    "table_snapshot",
    "tce_snapshot",
    "tess_eb_table",
    "toi_table",
]

BJD_OFFSET = 2457000.0
TOI_URL = "https://exofop.ipac.caltech.edu/tess/download_toi.php?sort=toi&output=csv"
CTOI_URL = "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?sort=ctoi&output=csv"
NEA_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
NEA_QUERY = (
    "select pl_name,hostname,tic_id,pl_orbper,pl_tranmid,pl_trandur,pl_trandep,discoverymethod "
    "from pscomppars"
)
TESS_EB_URL = "https://archive.stsci.edu/hlsps/tess-ebs/hlsp_tess-ebs_tess_lcf-ffi_s0001-s0026_tess_v1.0_cat.csv"
TCE_INDEX_URL = "https://archive.stsci.edu/tess/bulk_downloads/bulk_downloads_tce.html"
TCE_CATALOG_URL = "https://archive.stsci.edu/missions/tess/catalogs/tce/"
DEFAULT_MAX_AGE_DAYS = 7.0
TCE_MAX_AGE_DAYS = 365.0
SOURCE_NAMES = ("toi", "ctoi", "nea", "eb", "tce")
CTOI_EPOCH_BJD_RANGE = (2457500.0, 2462500.0)
CTOI_PERIOD_RANGE_D = (0.1, 5000.0)
CTOI_MIN_DEPTH_PPM = 1.0
CTOI_DURATION_IN_DAYS_USERS = ("montalto",)
CTOI_DURATION_IN_DAYS_BELOW = 1.0
CTOI_PPT_DEPTH_USERS = ("hawthorn",)
CTOI_PPT_DEPTH_BELOW = 100.0
CTOI_DEPTH_SCALES = (1.0e3, 1.0e6)
CTOI_DEPTH_MISMATCH_DEX = 1.0
CTOI_DEPTH_MATCH_DEX = 0.4
EARTH_RADII_PER_SOLAR_RADIUS = 109.1
HOURS_PER_DAY = 24.0
PPM_PER_UNIT = 1.0e6
PPM_PER_PERCENT = 1.0e4
TCE_FILE_PATTERN = re.compile(r"(tess\d+-s(\d{4})-s(\d{4})_dvr-tcestats\.csv)")
TCE_INDEX_STEM = "spoc_tce_index"
INDEX_MAX_AGE_DAYS = 30.0
TCE_BYTES_PER_SECTOR = 400_000
TCE_DUPLICATE_PERIOD_FRACTION = 0.01
TCE_DUPLICATE_PHASE_FRACTION = 0.05
TCE_DUPLICATE_EPOCH_D = 0.1
RUN_KEY_STRIDE = 10_000
TCE_CACHE_STEM = re.compile(r"^spoc_tce_s(\d{4})(?:_s(\d{4}))?$")
HEAD_TIMEOUT_S = (15.0, 60.0)
MIN_ROW_FRACTION = 0.8
MAX_FINITE_FRACTION_DROP = 0.2
REJECTION_BACKOFF_HOURS = 6.0
MAX_RECORDED_REASON_CHARS = 300

TOI_SCHEMA: dict[str, str] = {
    "tic_id": "int64",
    "toi": "float64",
    "host_name": "str",
    "tfopwg_disposition": "str",
    "source": "str",
    "detection": "str",
    "epoch_btjd": "float64",
    "period_d": "float64",
    "duration_h": "float64",
    "depth_ppm": "float64",
    "sectors": "str",
    "alerted_utc": "str",
    "updated_utc": "str",
    "comments": "str",
}
CTOI_SCHEMA: dict[str, str] = {
    "tic_id": "int64",
    "ctoi": "float64",
    "host_name": "str",
    "source": "str",
    "epoch_btjd": "float64",
    "period_d": "float64",
    "duration_h": "float64",
    "depth_ppm": "float64",
    "sectors": "str",
    "disposition": "str",
    "alerted_utc": "str",
    "updated_utc": "str",
    "quality_note": "str",
}
NEA_SCHEMA: dict[str, str] = {
    "tic_id": "int64",
    "pl_name": "str",
    "hostname": "str",
    "host_name": "str",
    "period_d": "float64",
    "epoch_btjd": "float64",
    "duration_h": "float64",
    "depth_ppm": "float64",
    "discovery_method": "str",
}
EB_SCHEMA: dict[str, str] = {
    "tic_id": "int64",
    "period_d": "float64",
    "epoch_btjd": "float64",
    "morphology": "float64",
    "depth_pri": "float64",
    "depth_sec": "float64",
    "width_pri": "float64",
    "width_sec": "float64",
    "sec_phase": "float64",
    "depth_pri_ppm": "float64",
    "depth_sec_ppm": "float64",
    "width_pri_h": "float64",
    "width_sec_h": "float64",
}
TCE_SCHEMA: dict[str, str] = {
    "tic_id": "int64",
    "planet_number": "int64",
    "host_name": "str",
    "epoch_btjd": "float64",
    "period_d": "float64",
    "duration_h": "float64",
    "depth_ppm": "float64",
    "model_snr": "float64",
    "max_mes": "float64",
    "sector": "int64",
    "sector_start": "int64",
    "sector_end": "int64",
}
TCE_INDEX_SCHEMA: dict[str, str] = {
    "name": "str",
    "sector_start": "int64",
    "sector_end": "int64",
}
SCHEMAS: dict[str, dict[str, str]] = {
    "toi": TOI_SCHEMA,
    "ctoi": CTOI_SCHEMA,
    "nea": NEA_SCHEMA,
    "eb": EB_SCHEMA,
    "tce": TCE_SCHEMA,
}


class TableError(RuntimeError):
    pass


def btjd_from_bjd(x: Any) -> Any:
    return x - BJD_OFFSET


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _conform(frame: pd.DataFrame, schema: dict[str, str]) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    for name, kind in schema.items():
        column = frame[name]
        if kind == "int64":
            out[name] = column.astype("int64")
        elif kind == "float64":
            out[name] = column.astype("float64")
        else:
            out[name] = column.astype(object)
    return out.reset_index(drop=True)


def empty_table(kind: str) -> pd.DataFrame:
    schema = SCHEMAS[kind]
    dtypes = {"int64": "int64", "float64": "float64", "str": "object"}
    return pd.DataFrame({name: pd.Series(dtype=dtypes[k]) for name, k in schema.items()})


def read_csv_text(text: str) -> pd.DataFrame:
    lines = text.lstrip("﻿").split("\n")
    start = 0
    while start < len(lines) and lines[start].startswith("#"):
        start += 1
    body = "\n".join(lines[start:])
    if not body.strip():
        raise TableError("table is empty")
    try:
        return pd.read_csv(StringIO(body), dtype=str, keep_default_na=False, na_values=[""])
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError) as exc:
        raise TableError(f"table is not parseable CSV: {exc}") from exc


def _require(raw: pd.DataFrame, names: Sequence[str], table: str) -> None:
    missing = [name for name in names if name not in raw.columns]
    if missing:
        raise TableError(f"{table}: raw table lacks columns {missing}")


def _first(raw: pd.DataFrame, names: Sequence[str]) -> pd.Series | None:
    for name in names:
        if name in raw.columns:
            return raw[name]
    return None


def _num(raw: pd.DataFrame, *names: str) -> pd.Series:
    column = _first(raw, names)
    if column is None:
        return pd.Series(np.nan, index=raw.index, dtype="float64")
    return pd.to_numeric(column, errors="coerce").astype("float64")


def _positive(series: pd.Series) -> pd.Series:
    return series.where(series > 0)


def _clean_text(value: Any) -> str:
    if value is None or (not isinstance(value, str) and bool(pd.isna(value))):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _text(raw: pd.DataFrame, *names: str) -> pd.Series:
    column = _first(raw, names)
    if column is None:
        return pd.Series("", index=raw.index, dtype=object)
    return column.map(_clean_text).astype(object)


def _iso_utc(raw: pd.DataFrame, *names: str) -> pd.Series:
    column = _first(raw, names)
    if column is None:
        return pd.Series("", index=raw.index, dtype=object)
    parsed = pd.to_datetime(column, errors="coerce", utc=True, format="ISO8601")
    return parsed.dt.strftime("%Y-%m-%dT%H:%M:%SZ").fillna("").astype(object)


def _integer_ids(raw: pd.DataFrame, name: str) -> tuple[pd.DataFrame, pd.Series]:
    ids = pd.to_numeric(raw[name], errors="coerce")
    keep = ids.notna()
    kept = raw.loc[keep].reset_index(drop=True)
    return kept, ids.loc[keep].astype("int64").reset_index(drop=True)


def _tic_hosts(tic: pd.Series) -> pd.Series:
    return ("TIC " + tic.astype(str)).astype(object)


def _numbered_hosts(prefix: str, numbers: pd.Series, fallback: pd.Series) -> pd.Series:
    whole = np.floor(numbers.to_numpy(dtype="float64"))
    names = [
        f"{prefix}{int(value)}" if np.isfinite(value) else other
        for value, other in zip(whole, fallback.tolist(), strict=True)
    ]
    return pd.Series(names, index=numbers.index, dtype=object)


def normalize_toi(raw: pd.DataFrame) -> pd.DataFrame:
    _require(raw, ("TIC ID", "TOI"), "toi")
    raw, tic = _integer_ids(raw, "TIC ID")
    toi = _num(raw, "TOI")
    frame = pd.DataFrame(
        {
            "tic_id": tic,
            "toi": toi,
            "host_name": _numbered_hosts("TOI-", toi, _tic_hosts(tic)),
            "tfopwg_disposition": _text(raw, "TFOPWG Disposition"),
            "source": _text(raw, "Source"),
            "detection": _text(raw, "Detection"),
            "epoch_btjd": btjd_from_bjd(_num(raw, "Epoch (BJD)")),
            "period_d": _positive(_num(raw, "Period (days)")),
            "duration_h": _positive(_num(raw, "Duration (hours)", "Duration (hrs)")),
            "depth_ppm": _positive(_num(raw, "Depth (ppm)", "Depth ppm")),
            "sectors": _text(raw, "Sectors"),
            "alerted_utc": _iso_utc(raw, "Date TOI Alerted (UTC)"),
            "updated_utc": _iso_utc(raw, "Date TOI Updated (UTC)"),
            "comments": _text(raw, "Comments"),
        }
    )
    return _conform(frame, TOI_SCHEMA)


def _joined_notes(size: int, flags: Sequence[tuple[pd.Series, str]]) -> pd.Series:
    notes = np.full(size, "", dtype=object)
    for mask, token in flags:
        for position in np.flatnonzero(mask.to_numpy(dtype=bool)):
            notes[position] = f"{notes[position]},{token}" if notes[position] else token
    return pd.Series(notes, dtype=object)


def _reference_depth_ppm(raw: pd.DataFrame) -> pd.Series:
    ratio = _num(raw, "Rad_p/Rad_s")
    from_ratio = (ratio**2 * PPM_PER_UNIT).where((ratio > 0.0) & (ratio < 1.0))
    planet = _num(raw, "Planet Radius (R_Earth)")
    star = _num(raw, "Stellar Radius (R_Sun)")
    with np.errstate(divide="ignore", invalid="ignore"):
        from_radius = ((planet / (EARTH_RADII_PER_SOLAR_RADIUS * star)) ** 2 * PPM_PER_UNIT).where(
            (planet > 0.0) & (star > 0.0)
        )
    return from_ratio.fillna(from_radius)


def _dex(value: pd.Series, reference: pd.Series) -> pd.Series:
    return pd.Series(
        np.abs(np.log10((value / reference).to_numpy(dtype="float64"))), index=value.index
    )


def _radius_depth_scale(depth: pd.Series, reference: pd.Series, skip: pd.Series) -> pd.Series:
    scale = pd.Series(1.0, index=depth.index, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        mismatch = (_dex(depth, reference) > CTOI_DEPTH_MISMATCH_DEX) & ~skip
        for factor in CTOI_DEPTH_SCALES:
            fits = _dex(depth * factor, reference) <= CTOI_DEPTH_MATCH_DEX
            scale = scale.where(~(mismatch & fits & (scale == 1.0)), factor)
    return scale


def normalize_ctoi(raw: pd.DataFrame) -> pd.DataFrame:
    _require(raw, ("TIC ID", "CTOI"), "ctoi")
    raw, tic = _integer_ids(raw, "TIC ID")
    tfopwg = _text(raw, "TFOPWG Disposition")
    user = _text(raw, "User Disposition", "Disposition")
    contributor = _text(raw, "User").str.lower()

    epoch_bjd = _num(raw, "Transit Epoch (BJD)", "Epoch (BJD)")
    epoch_low, epoch_high = CTOI_EPOCH_BJD_RANGE
    bad_epoch = epoch_bjd.notna() & ~epoch_bjd.between(epoch_low, epoch_high)

    period = _positive(_num(raw, "Period (days)"))
    period_low, period_high = CTOI_PERIOD_RANGE_D
    bad_period = period.notna() & ~((period > period_low) & (period < period_high))

    stored_depth = _positive(_num(raw, "Depth ppm", "Depth (ppm)"))
    ppt_depth = contributor.isin(CTOI_PPT_DEPTH_USERS) & (stored_depth < CTOI_PPT_DEPTH_BELOW)
    radius_scale = _radius_depth_scale(stored_depth, _reference_depth_ppm(raw), ppt_depth)
    scale = radius_scale.where(~ppt_depth, CTOI_DEPTH_SCALES[0])
    depth = stored_depth * scale
    rescaled = radius_scale != 1.0
    bad_depth = depth.notna() & (depth < CTOI_MIN_DEPTH_PPM)
    unit_uncertain = (
        depth.notna() & ~bad_depth & (depth < CTOI_PPT_DEPTH_BELOW) & ~ppt_depth & ~rescaled
    )

    duration = _positive(_num(raw, "Duration (hrs)", "Duration (hours)"))
    in_days = (
        contributor.isin(CTOI_DURATION_IN_DAYS_USERS)
        & duration.notna()
        & (duration < CTOI_DURATION_IN_DAYS_BELOW)
    )

    notes = _joined_notes(
        len(raw),
        [
            (bad_epoch, "epoch_out_of_range"),
            (bad_period, "period_out_of_range"),
            (bad_depth, "depth_below_1ppm"),
            (in_days, "duration_days_to_hours"),
            (ppt_depth, "depth_ppt_to_ppm"),
            (rescaled, "depth_unit_from_radius_ratio"),
            (unit_uncertain, "depth_unit_uncertain"),
        ],
    )
    if bool((notes != "").any()):
        log.warning(
            "tables.ctoi_invalid_values",
            epoch=int(bad_epoch.sum()),
            period=int(bad_period.sum()),
            depth=int(bad_depth.sum()),
            duration_converted=int(in_days.sum()),
            depth_ppt=int(ppt_depth.sum()),
            depth_rescaled=int(rescaled.sum()),
            depth_unit_uncertain=int(unit_uncertain.sum()),
            contributors=int(contributor[bad_epoch].nunique()),
        )

    frame = pd.DataFrame(
        {
            "tic_id": tic,
            "ctoi": _num(raw, "CTOI"),
            "host_name": _tic_hosts(tic),
            "source": _text(raw, "Discovery Data Source", "Source"),
            "epoch_btjd": btjd_from_bjd(epoch_bjd.where(~bad_epoch)),
            "period_d": period.where(~bad_period),
            "duration_h": duration.where(~in_days, duration * HOURS_PER_DAY),
            "depth_ppm": depth.where(~bad_depth),
            "sectors": _text(raw, "Sectors"),
            "disposition": tfopwg.where(tfopwg != "", user),
            "alerted_utc": _iso_utc(raw, "Date CTOI Alerted (UTC)", "Date TOI Alerted (UTC)"),
            "updated_utc": _iso_utc(raw, "CTOI lastmod"),
            "quality_note": notes,
        }
    )
    return _conform(frame, CTOI_SCHEMA)


def normalize_nea(raw: pd.DataFrame) -> pd.DataFrame:
    _require(raw, ("tic_id",), "nea")
    digits = raw["tic_id"].map(_clean_text).str.extract(r"(\d+)", expand=False)
    kept = raw.loc[digits.notna()].reset_index(drop=True)
    tic = digits.loc[digits.notna()].astype("int64").reset_index(drop=True)
    hostname = _text(kept, "hostname")
    frame = pd.DataFrame(
        {
            "tic_id": tic,
            "pl_name": _text(kept, "pl_name"),
            "hostname": hostname,
            "host_name": hostname.where(hostname != "", _tic_hosts(tic)),
            "period_d": _positive(_num(kept, "pl_orbper")),
            "epoch_btjd": btjd_from_bjd(_num(kept, "pl_tranmid")),
            "duration_h": _positive(_num(kept, "pl_trandur")),
            "depth_ppm": _positive(_num(kept, "pl_trandep") * PPM_PER_PERCENT),
            "discovery_method": _text(kept, "discoverymethod"),
        }
    )
    return _conform(frame, NEA_SCHEMA)


def normalize_tess_eb(raw: pd.DataFrame) -> pd.DataFrame:
    _require(raw, ("tess_id",), "tess_eb")
    raw, tic = _integer_ids(raw, "tess_id")

    def pick(primary: str, fallback: str) -> pd.Series:
        return _num(raw, primary).fillna(_num(raw, fallback))

    def phase_offset(primary: str, secondary: str) -> pd.Series:
        return (_num(raw, secondary) - _num(raw, primary)) % 1.0

    def depth_ppm(fraction: pd.Series) -> pd.Series:
        return (fraction * PPM_PER_UNIT).where((fraction > 0.0) & (fraction <= 1.0))

    def width_hours(phase_width: pd.Series) -> pd.Series:
        return (phase_width * period * HOURS_PER_DAY).where(phase_width > 0.0)

    morphology = _num(raw, "morph_coeff")
    period = _positive(_num(raw, "period"))
    depth_pri = pick("prim_depth_pf", "prim_depth_2g")
    depth_sec = pick("sec_depth_pf", "sec_depth_2g")
    width_pri = pick("prim_width_pf", "prim_width_2g")
    width_sec = pick("sec_width_pf", "sec_width_2g")
    frame = pd.DataFrame(
        {
            "tic_id": tic,
            "period_d": period,
            "epoch_btjd": _num(raw, "bjd0"),
            "morphology": morphology.where(morphology >= 0),
            "depth_pri": depth_pri,
            "depth_sec": depth_sec,
            "width_pri": width_pri,
            "width_sec": width_sec,
            "sec_phase": phase_offset("prim_pos_pf", "sec_pos_pf").fillna(
                phase_offset("prim_pos_2g", "sec_pos_2g")
            ),
            "depth_pri_ppm": depth_ppm(depth_pri),
            "depth_sec_ppm": depth_ppm(depth_sec),
            "width_pri_h": width_hours(width_pri),
            "width_sec_h": width_hours(width_sec),
        }
    )
    return _conform(frame, EB_SCHEMA)


def normalize_spoc_tce(
    raw: pd.DataFrame,
    sector: int,
    sector_start: int | None = None,
    sector_end: int | None = None,
) -> pd.DataFrame:
    _require(raw, ("ticid", "tce_plnt_num"), "spoc_tce")
    raw, tic = _integer_ids(raw, "ticid")
    planet = _num(raw, "tce_plnt_num").fillna(1.0).astype("int64")
    first = int(sector) if sector_start is None else int(sector_start)
    last = int(sector) if sector_end is None else int(sector_end)
    frame = pd.DataFrame(
        {
            "tic_id": tic,
            "planet_number": planet,
            "host_name": _tic_hosts(tic),
            "epoch_btjd": _num(raw, "tce_time0bt"),
            "period_d": _positive(_num(raw, "tce_period")),
            "duration_h": _positive(_num(raw, "tce_duration")),
            "depth_ppm": _positive(_num(raw, "tce_depth")),
            "model_snr": _num(raw, "tce_model_snr").where(lambda s: s >= 0),
            "max_mes": _num(raw, "tce_max_mult_ev").where(lambda s: s >= 0),
            "sector": pd.Series(int(sector), index=raw.index, dtype="int64"),
            "sector_start": pd.Series(first, index=raw.index, dtype="int64"),
            "sector_end": pd.Series(last, index=raw.index, dtype="int64"),
        }
    )
    return _conform(frame, TCE_SCHEMA)


def _decode(response: requests.Response) -> str:
    text = response.content.decode("utf-8-sig", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def fetch_text(
    session: requests.Session,
    url: str,
    cfg: SoloConfig,
    *,
    params: dict[str, str] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[str, str]:
    last = "no attempt was made"
    retry_max = cfg.data.retry_max
    for attempt in range(retry_max + 1):
        try:
            response = session.get(url, params=params, timeout=REQUEST_TIMEOUT_S)
        except (
            requests.ConnectionError,
            requests.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ) as exc:
            last = f"{type(exc).__name__}: {exc}"
        except requests.RequestException as exc:
            raise TableError(f"{url}: {type(exc).__name__}: {exc}") from exc
        else:
            if response.status_code in RETRIABLE_STATUS:
                last = f"HTTP {response.status_code}"
            elif response.status_code >= 400:
                raise TableError(f"{url}: HTTP {response.status_code}")
            else:
                return _decode(response), response.url
        if attempt >= retry_max:
            break
        delay = cfg.data.retry_base_s * 2**attempt
        log.warning("tables.retry", url=url, attempt=attempt + 1, delay_s=delay, error=last)
        sleep(delay)
    raise TableError(f"{url}: gave up after {retry_max + 1} attempts: {last}")


def _paths(cfg: SoloConfig, stem: str) -> tuple[Path, Path]:
    directory = tables_dir(cfg)
    return directory / f"{stem}.csv", directory / f"{stem}.json"


def _read_cached_text(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        return path.read_bytes().decode("utf-8")
    except (OSError, UnicodeError) as exc:
        log.warning("tables.cache_unreadable", path=str(path), error=str(exc))
        return None


def _read_sidecar(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("tables.sidecar_unreadable", path=str(path), error=str(exc))
        return None
    return payload if isinstance(payload, dict) else None


def _parse_time(value: Any) -> datetime | None:
    try:
        moment = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def _age_days(sidecar: dict[str, Any] | None) -> float:
    if sidecar is None:
        return float("inf")
    fetched = _parse_time(sidecar.get("fetched_at"))
    if fetched is None:
        return float("inf")
    return max(0.0, (_utcnow() - fetched).total_seconds() / 86400.0)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _last_failure(sidecar: dict[str, Any] | None) -> dict[str, Any] | None:
    failure = None if sidecar is None else sidecar.get("last_failure")
    return failure if isinstance(failure, dict) else None


def _rejection_active(sidecar: dict[str, Any] | None) -> bool:
    failure = _last_failure(sidecar)
    if failure is None or failure.get("kind") != "rejected":
        return False
    moment = _parse_time(failure.get("at"))
    if moment is None:
        return False
    return (_utcnow() - moment).total_seconds() < REJECTION_BACKOFF_HOURS * 3600.0


def _record_failure(
    meta_path: Path, sidecar: dict[str, Any] | None, kind: str, reason: str
) -> None:
    if sidecar is None:
        return
    failure = {
        "at": _utcnow().isoformat(),
        "kind": kind,
        "reason": reason[:MAX_RECORDED_REASON_CHARS],
    }
    try:
        atomic_write_text(
            meta_path, json.dumps({**sidecar, "last_failure": failure}, indent=1, sort_keys=True)
        )
    except OSError as exc:
        log.warning("tables.sidecar_write_failed", path=str(meta_path), error=str(exc))


def _store(
    csv_path: Path, meta_path: Path, text: str, url: str, n_rows: int, extra: dict[str, Any]
) -> None:
    meta = {
        "fetched_at": _utcnow().isoformat(),
        "url": url,
        "n_rows": int(n_rows),
        "sha256": _sha256_text(text),
        **extra,
    }
    atomic_write_text(csv_path, text)
    atomic_write_text(meta_path, json.dumps(meta, indent=1, sort_keys=True))


@dataclass(frozen=True)
class _Spec:
    required: tuple[tuple[str, ...], ...] = ()
    finite: tuple[str, ...] = ()
    relative_guard: bool = True


NO_SPEC = _Spec()
EPHEMERIS_COLUMNS = ("epoch_btjd", "period_d")
TOI_SPEC = _Spec(
    required=(("Epoch (BJD)",), ("Period (days)",), ("Duration (hours)", "Duration (hrs)")),
    finite=EPHEMERIS_COLUMNS,
)
CTOI_SPEC = _Spec(
    required=(
        ("Transit Epoch (BJD)", "Epoch (BJD)"),
        ("Period (days)",),
        ("Duration (hrs)", "Duration (hours)"),
    ),
    finite=EPHEMERIS_COLUMNS,
)
NEA_SPEC = _Spec(
    required=(("pl_orbper",), ("pl_tranmid",), ("pl_trandur",), ("pl_trandep",)),
    finite=EPHEMERIS_COLUMNS,
)
EB_SPEC = _Spec(required=(("period",), ("bjd0",)), finite=EPHEMERIS_COLUMNS)
TCE_SPEC = _Spec(
    required=(("tce_period",), ("tce_time0bt",), ("tce_duration",)),
    finite=EPHEMERIS_COLUMNS,
    relative_guard=False,
)


def _parse(
    text: str,
    normalizer: Callable[[pd.DataFrame], pd.DataFrame],
    spec: _Spec = NO_SPEC,
    table: str = "table",
) -> tuple[pd.DataFrame, int]:
    raw = read_csv_text(text)
    absent = [" or ".join(group) for group in spec.required if not set(group) & set(raw.columns)]
    if absent:
        raise TableError(f"{table}: raw table lacks columns {absent}")
    frame = normalizer(raw)
    if raw.empty or frame.empty:
        raise TableError(f"{table}: table has no usable rows")
    for column in spec.finite:
        if column in frame.columns and not np.isfinite(frame[column].to_numpy("float64")).any():
            raise TableError(f"{table}: no finite value in {column}")
    return frame, len(raw)


def _finite_fraction(frame: pd.DataFrame, column: str) -> float:
    if column not in frame.columns or frame.empty:
        return 0.0
    return float(np.isfinite(frame[column].to_numpy("float64")).mean())


def _guard_against_previous(
    table: str,
    frame: pd.DataFrame,
    n_rows: int,
    cached: str,
    normalizer: Callable[[pd.DataFrame], pd.DataFrame],
    spec: _Spec,
) -> None:
    try:
        previous, previous_rows = _parse(cached, normalizer, spec, table)
    except TableError:
        return
    if previous_rows and n_rows < MIN_ROW_FRACTION * previous_rows:
        raise TableError(f"{table}: {n_rows} rows against {previous_rows} in the cached table")
    for column in spec.finite:
        before = _finite_fraction(previous, column)
        after = _finite_fraction(frame, column)
        if after < before - MAX_FINITE_FRACTION_DROP:
            raise TableError(
                f"{table}: finite fraction of {column} fell from {before:.2f} to {after:.2f}"
            )


def _load(
    cfg: SoloConfig,
    stem: str,
    fetch: Callable[[requests.Session], tuple[str, str]],
    normalizer: Callable[[pd.DataFrame], pd.DataFrame],
    *,
    refresh: bool,
    max_age_days: float,
    session: requests.Session | None,
    extra: dict[str, Any] | None = None,
    spec: _Spec = NO_SPEC,
    accept_shrink: bool = False,
    guard: DownloadSession | None = None,
    expected_bytes: int = TABLE_BYTES,
) -> pd.DataFrame:
    csv_path, meta_path = _paths(cfg, stem)
    sidecar = _read_sidecar(meta_path)
    cached = _read_cached_text(csv_path)
    if cached is not None and sidecar is not None and sidecar.get("sha256") != _sha256_text(cached):
        log.warning("tables.cache_checksum_mismatch", path=str(csv_path))
        sidecar = None
    if cached is not None and not refresh:
        age = _age_days(sidecar)
        backing_off = age > max_age_days and _rejection_active(sidecar)
        if age <= max_age_days or backing_off:
            try:
                frame = _parse(cached, normalizer, spec, stem)[0]
            except TableError as exc:
                log.warning("tables.cache_invalid", path=str(csv_path), error=str(exc))
            else:
                if backing_off:
                    log.warning("tables.rejection_backoff", table=stem, age_days=age)
                return frame

    def serve_cache(kind: str, exc: Exception) -> pd.DataFrame:
        if cached is None:
            raise TableError(f"{stem}: fetch failed and no cache is available: {exc}") from exc
        _record_failure(meta_path, sidecar, kind, str(exc))
        log.warning("tables.stale_cache", table=stem, error=str(exc), age_days=_age_days(sidecar))
        try:
            return _parse(cached, normalizer, spec, stem)[0]
        except TableError as cache_exc:
            raise TableError(f"{stem}: fetch failed and cache is invalid: {cache_exc}") from exc

    active_guard = resolve_guard(cfg, guard)
    try:
        active_guard.allow(expected_bytes, what=stem)
    except DownloadBlocked as exc:
        return serve_cache("blocked", exc)
    try:
        text, url = fetch(session or new_session())
    except (TableError, requests.RequestException) as exc:
        return serve_cache("fetch", exc)
    active_guard.record(len(text.encode("utf-8")))
    try:
        frame, n_rows = _parse(text, normalizer, spec, stem)
        if cached is not None and spec.relative_guard and not accept_shrink:
            _guard_against_previous(stem, frame, n_rows, cached, normalizer, spec)
    except TableError as exc:
        log.error("tables.fetch_rejected", table=stem, url=url, error=str(exc))
        return serve_cache("rejected", exc)
    try:
        _store(csv_path, meta_path, text, url, n_rows, extra or {})
    except OSError as exc:
        log.warning("tables.cache_write_failed", table=stem, error=str(exc))
    log.info("tables.fetched", table=stem, rows=n_rows, url=url)
    return frame


def toi_table(
    cfg: SoloConfig,
    *,
    refresh: bool = False,
    max_age_days: float = DEFAULT_MAX_AGE_DAYS,
    session: requests.Session | None = None,
    accept_shrink: bool = False,
    guard: DownloadSession | None = None,
) -> pd.DataFrame:
    return _load(
        cfg,
        "toi",
        lambda s: fetch_text(s, TOI_URL, cfg),
        normalize_toi,
        refresh=refresh,
        max_age_days=max_age_days,
        session=session,
        spec=TOI_SPEC,
        accept_shrink=accept_shrink,
        guard=guard,
    )


def ctoi_table(
    cfg: SoloConfig,
    *,
    refresh: bool = False,
    max_age_days: float = DEFAULT_MAX_AGE_DAYS,
    session: requests.Session | None = None,
    accept_shrink: bool = False,
    guard: DownloadSession | None = None,
) -> pd.DataFrame:
    return _load(
        cfg,
        "ctoi",
        lambda s: fetch_text(s, CTOI_URL, cfg),
        normalize_ctoi,
        refresh=refresh,
        max_age_days=max_age_days,
        session=session,
        spec=CTOI_SPEC,
        accept_shrink=accept_shrink,
        guard=guard,
    )


def nea_table(
    cfg: SoloConfig,
    *,
    refresh: bool = False,
    max_age_days: float = DEFAULT_MAX_AGE_DAYS,
    session: requests.Session | None = None,
    accept_shrink: bool = False,
    guard: DownloadSession | None = None,
) -> pd.DataFrame:
    params = {"query": NEA_QUERY, "format": "csv"}
    return _load(
        cfg,
        "nea",
        lambda s: fetch_text(s, NEA_URL, cfg, params=params),
        normalize_nea,
        refresh=refresh,
        max_age_days=max_age_days,
        session=session,
        spec=NEA_SPEC,
        accept_shrink=accept_shrink,
        guard=guard,
    )


def tess_eb_table(
    cfg: SoloConfig,
    *,
    refresh: bool = False,
    max_age_days: float = DEFAULT_MAX_AGE_DAYS,
    session: requests.Session | None = None,
    accept_shrink: bool = False,
    guard: DownloadSession | None = None,
) -> pd.DataFrame:
    return _load(
        cfg,
        "tess_eb",
        lambda s: fetch_text(s, TESS_EB_URL, cfg),
        normalize_tess_eb,
        refresh=refresh,
        max_age_days=max_age_days,
        session=session,
        spec=EB_SPEC,
        accept_shrink=accept_shrink,
        guard=guard,
    )


def spoc_tce_file_name(index_html: str, sector: int) -> str:
    pattern = re.compile(rf"tess\d+-s{sector:04d}-s{sector:04d}_dvr-tcestats\.csv")
    names = sorted(set(pattern.findall(index_html)))
    if not names:
        raise TableError(f"no SPOC TCE statistics file is listed for sector {sector}")
    return names[-1]


@dataclass(frozen=True)
class TceFile:
    name: str
    sector_start: int
    sector_end: int

    @property
    def stem(self) -> str:
        if self.sector_start == self.sector_end:
            return f"spoc_tce_s{self.sector_start:04d}"
        return f"spoc_tce_s{self.sector_start:04d}_s{self.sector_end:04d}"

    @property
    def url(self) -> str:
        return TCE_CATALOG_URL + self.name

    @property
    def n_sectors(self) -> int:
        return self.sector_end - self.sector_start + 1


@dataclass(frozen=True)
class TceFileInfo:
    name: str
    url: str
    sector_start: int
    sector_end: int
    size_bytes: int | None
    cached: bool

    @property
    def download_bytes(self) -> int:
        return 0 if self.cached or self.size_bytes is None else int(self.size_bytes)


TCE_INDEX_SPEC = _Spec(required=(("name",), ("sector_start",), ("sector_end",)))


def _tce_index_text(index_html: str) -> str:
    found = sorted(set(TCE_FILE_PATTERN.findall(index_html)))
    lines = ["name,sector_start,sector_end"]
    lines.extend(f"{name},{int(first)},{int(last)}" for name, first, last in found)
    return "\n".join(lines) + "\n"


def normalize_tce_index(raw: pd.DataFrame) -> pd.DataFrame:
    _require(raw, ("name", "sector_start", "sector_end"), "spoc_tce_index")
    first = pd.to_numeric(raw["sector_start"], errors="coerce")
    last = pd.to_numeric(raw["sector_end"], errors="coerce")
    keep = first.notna() & last.notna() & (first <= last)
    frame = pd.DataFrame(
        {"name": _text(raw, "name"), "sector_start": first, "sector_end": last}
    ).loc[keep]
    return _conform(frame.reset_index(drop=True), TCE_INDEX_SCHEMA)


def _files_from_index(index: pd.DataFrame, sector: int) -> list[TceFile]:
    chosen: dict[tuple[int, int], str] = {}
    ordered = index.sort_values("name", kind="stable")
    for name, first, last in zip(
        ordered["name"].tolist(),
        ordered["sector_start"].tolist(),
        ordered["sector_end"].tolist(),
        strict=True,
    ):
        if first <= sector <= last:
            chosen[(int(first), int(last))] = str(name)
    return [TceFile(name, first, last) for (first, last), name in sorted(chosen.items())]


def _cached_tce_files(cfg: SoloConfig, sector: int) -> list[TceFile]:
    found: list[TceFile] = []
    for path in sorted(tables_dir(cfg).glob("spoc_tce_s*.csv")):
        match = TCE_CACHE_STEM.match(path.stem)
        if match is None:
            continue
        first = int(match.group(1))
        last = int(match.group(2) or match.group(1))
        if first <= sector <= last:
            found.append(TceFile("", first, last))
    return found


def _known_tce_files(cfg: SoloConfig, sector: int) -> list[TceFile]:
    csv_path, _ = _paths(cfg, TCE_INDEX_STEM)
    text = _read_cached_text(csv_path)
    if text is not None:
        try:
            files = _files_from_index(normalize_tce_index(read_csv_text(text)), sector)
        except TableError:
            files = []
        if files:
            return files
    return _cached_tce_files(cfg, sector)


def spoc_tce_files(
    sector: int,
    cfg: SoloConfig,
    *,
    refresh: bool = False,
    session: requests.Session | None = None,
    guard: DownloadSession | None = None,
) -> list[TceFile]:
    def fetch(s: requests.Session) -> tuple[str, str]:
        html, url = fetch_text(s, TCE_INDEX_URL, cfg)
        return _tce_index_text(html), url

    try:
        index = _load(
            cfg,
            TCE_INDEX_STEM,
            fetch,
            normalize_tce_index,
            refresh=refresh,
            max_age_days=INDEX_MAX_AGE_DAYS,
            session=session,
            spec=TCE_INDEX_SPEC,
            guard=guard,
        )
    except TableError as exc:
        files = _cached_tce_files(cfg, sector)
        if not files:
            raise
        log.warning("tables.tce_index_unavailable", sector=sector, error=str(exc))
        return files
    files = _files_from_index(index, sector)
    if not files:
        raise TableError(f"no SPOC TCE statistics file is listed for sector {sector}")
    return files


def _head_size(session: requests.Session, url: str) -> int | None:
    try:
        response = session.head(
            url,
            timeout=HEAD_TIMEOUT_S,
            allow_redirects=True,
            headers={"Accept-Encoding": "identity"},
        )
    except requests.RequestException as exc:
        log.warning("tables.head_failed", url=url, error=f"{type(exc).__name__}: {exc}")
        return None
    if response.status_code >= 400:
        log.warning("tables.head_failed", url=url, error=f"HTTP {response.status_code}")
        return None
    try:
        return int(response.headers["Content-Length"])
    except (KeyError, TypeError, ValueError):
        return None


def spoc_tce_files_needed(
    sector: int,
    cfg: SoloConfig,
    *,
    refresh: bool = False,
    session: requests.Session | None = None,
    guard: DownloadSession | None = None,
) -> list[TceFileInfo]:
    shared = session or new_session()
    infos: list[TceFileInfo] = []
    for file in spoc_tce_files(sector, cfg, refresh=refresh, session=shared, guard=guard):
        csv_path, _ = _paths(cfg, file.stem)
        cached = csv_path.is_file()
        size: int | None
        if cached:
            size = csv_path.stat().st_size
        else:
            size = _head_size(shared, file.url) if file.name else None
        infos.append(
            TceFileInfo(
                name=file.name or csv_path.name,
                url=file.url if file.name else "",
                sector_start=file.sector_start,
                sector_end=file.sector_end,
                size_bytes=size,
                cached=cached,
            )
        )
    return infos


def _signal_duplicate(kept_period: float, kept_epoch: float, period: float, epoch: float) -> bool:
    kept_has = math.isfinite(kept_period) and kept_period > 0.0
    has = math.isfinite(period) and period > 0.0
    if kept_has != has or not (math.isfinite(kept_epoch) and math.isfinite(epoch)):
        return False
    if not has:
        return abs(epoch - kept_epoch) <= TCE_DUPLICATE_EPOCH_D
    if abs(period - kept_period) > TCE_DUPLICATE_PERIOD_FRACTION * kept_period:
        return False
    cycles = (epoch - kept_epoch) / kept_period
    return abs(cycles - round(cycles)) <= TCE_DUPLICATE_PHASE_FRACTION


def dedupe_tces(frame: pd.DataFrame) -> pd.DataFrame:
    if len(frame) < 2:
        return frame.reset_index(drop=True)
    first = frame["sector_start"].to_numpy(dtype="int64")
    last = frame["sector_end"].to_numpy(dtype="int64")
    order = np.lexsort(
        (
            frame["planet_number"].to_numpy(dtype="int64"),
            -last,
            -(last - first),
            frame["tic_id"].to_numpy(dtype="int64"),
        )
    )
    ordered = frame.iloc[order].reset_index(drop=True)
    tics = ordered["tic_id"].to_numpy(dtype="int64")
    periods = ordered["period_d"].to_numpy(dtype="float64")
    epochs = ordered["epoch_btjd"].to_numpy(dtype="float64")
    runs = ordered["sector_start"].to_numpy(dtype="int64") * RUN_KEY_STRIDE + ordered[
        "sector_end"
    ].to_numpy(dtype="int64")
    keep = np.ones(len(ordered), dtype=bool)
    for rows in np.split(np.arange(len(ordered)), np.flatnonzero(np.diff(tics)) + 1):
        kept: list[int] = []
        for i in rows.tolist():
            if any(
                runs[k] != runs[i]
                and _signal_duplicate(periods[k], epochs[k], periods[i], epochs[i])
                for k in kept
            ):
                keep[i] = False
            else:
                kept.append(i)
    return ordered.loc[keep].reset_index(drop=True)


def _load_tce_file(
    file: TceFile,
    sector: int,
    cfg: SoloConfig,
    *,
    refresh: bool,
    max_age_days: float,
    session: requests.Session | None,
    accept_shrink: bool,
    guard: DownloadSession | None,
) -> pd.DataFrame:
    def fetch(s: requests.Session) -> tuple[str, str]:
        if not file.name:
            raise TableError(f"{file.stem}: no download source is known for this file")
        return fetch_text(s, file.url, cfg)

    extra: dict[str, Any] = {"sector_start": file.sector_start, "sector_end": file.sector_end}
    if file.n_sectors == 1:
        extra["sector"] = int(sector)
    return _load(
        cfg,
        file.stem,
        fetch,
        lambda raw: normalize_spoc_tce(raw, sector, file.sector_start, file.sector_end),
        refresh=refresh,
        max_age_days=max_age_days,
        session=session,
        extra=extra,
        spec=TCE_SPEC,
        accept_shrink=accept_shrink,
        guard=guard,
        expected_bytes=max(TABLE_BYTES, TCE_BYTES_PER_SECTOR * file.n_sectors),
    )


def spoc_tce_table(
    sector: int,
    cfg: SoloConfig,
    *,
    refresh: bool = False,
    max_age_days: float = TCE_MAX_AGE_DAYS,
    session: requests.Session | None = None,
    accept_shrink: bool = False,
    guard: DownloadSession | None = None,
) -> pd.DataFrame:
    shared = session or new_session()
    files = spoc_tce_files(sector, cfg, refresh=refresh, session=shared, guard=guard)
    frames: list[pd.DataFrame] = []
    failures: list[str] = []
    for file in files:
        try:
            frames.append(
                _load_tce_file(
                    file,
                    sector,
                    cfg,
                    refresh=refresh,
                    max_age_days=max_age_days,
                    session=shared,
                    accept_shrink=accept_shrink,
                    guard=guard,
                )
            )
        except TableError as exc:
            failures.append(f"{file.stem}: {exc}")
            log.error("tables.tce_file_unavailable", sector=sector, file=file.stem, error=str(exc))
    if failures:
        raise TableError("; ".join(failures))
    return dedupe_tces(pd.concat(frames, ignore_index=True))


def _index(frame: pd.DataFrame) -> dict[int, np.ndarray]:
    positions: dict[int, list[int]] = {}
    for position, tic_id in enumerate(frame["tic_id"].to_numpy(dtype="int64").tolist()):
        positions.setdefault(tic_id, []).append(position)
    return {tic_id: np.asarray(rows, dtype=np.int64) for tic_id, rows in positions.items()}


@dataclass(frozen=True)
class TableSnapshot:
    table: str
    url: str
    fetched_at: str
    sha256: str
    n_rows: int
    age_days: float | None
    stale: bool
    stale_reason: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "table": self.table,
            "url": self.url,
            "fetched_at": self.fetched_at,
            "sha256": self.sha256,
            "n_rows": self.n_rows,
            "age_days": self.age_days,
            "stale": self.stale,
            "stale_reason": self.stale_reason,
        }


def table_snapshot(
    cfg: SoloConfig, stem: str, *, max_age_days: float = DEFAULT_MAX_AGE_DAYS
) -> TableSnapshot | None:
    csv_path, meta_path = _paths(cfg, stem)
    cached = _read_cached_text(csv_path)
    if cached is None:
        return None
    sidecar = _read_sidecar(meta_path)
    digest = _sha256_text(cached)
    if sidecar is None or sidecar.get("sha256") != digest:
        try:
            n_rows = len(read_csv_text(cached))
        except TableError:
            n_rows = 0
        return TableSnapshot(
            table=stem,
            url="" if sidecar is None else str(sidecar.get("url", "")),
            fetched_at="",
            sha256=digest,
            n_rows=n_rows,
            age_days=None,
            stale=True,
            stale_reason="sidecar missing or not matching the cached table",
        )
    age = _age_days(sidecar)
    failure = _last_failure(sidecar)
    stale = failure is not None or age > max_age_days
    if failure is not None:
        reason = f"last refresh {failure.get('kind', 'failed')}: {failure.get('reason', '')}"
    elif stale:
        reason = f"older than {max_age_days:g} days"
    else:
        reason = ""
    return TableSnapshot(
        table=stem,
        url=str(sidecar.get("url", "")),
        fetched_at=str(sidecar.get("fetched_at", "")),
        sha256=digest,
        n_rows=int(sidecar.get("n_rows", 0)),
        age_days=age if np.isfinite(age) else None,
        stale=stale,
        stale_reason=reason,
    )


def tce_snapshot(cfg: SoloConfig, sector: int) -> TableSnapshot | None:
    files = _known_tce_files(cfg, sector)
    parts: list[TableSnapshot] = []
    absent: list[str] = []
    for file in files:
        part = table_snapshot(cfg, file.stem, max_age_days=TCE_MAX_AGE_DAYS)
        if part is None:
            absent.append(file.stem)
        else:
            parts.append(part)
    if not parts:
        return None
    if len(files) == 1:
        return parts[0]
    reasons = [f"{p.table}: {p.stale_reason}" for p in parts if p.stale and p.stale_reason]
    if absent:
        reasons.append("no cached copy of " + ", ".join(absent))
    ages = [p.age_days for p in parts]
    stamps = [p.fetched_at for p in parts if p.fetched_at]
    digest = hashlib.sha256("".join(sorted(p.sha256 for p in parts)).encode("utf-8"))
    return TableSnapshot(
        table=f"spoc_tce_s{int(sector):04d}",
        url=" ".join(p.url for p in parts if p.url),
        fetched_at=min(stamps) if len(stamps) == len(parts) else "",
        sha256=digest.hexdigest(),
        n_rows=sum(p.n_rows for p in parts),
        age_days=None if any(a is None for a in ages) else max(a for a in ages if a is not None),
        stale=bool(absent) or any(p.stale for p in parts),
        stale_reason="; ".join(reasons),
    )


@dataclass
class KnownSources:
    toi: pd.DataFrame = field(default_factory=lambda: empty_table("toi"))
    ctoi: pd.DataFrame = field(default_factory=lambda: empty_table("ctoi"))
    nea: pd.DataFrame = field(default_factory=lambda: empty_table("nea"))
    eb: pd.DataFrame = field(default_factory=lambda: empty_table("eb"))
    tce: pd.DataFrame = field(default_factory=lambda: empty_table("tce"))
    sector: int | None = None
    snapshots: dict[str, TableSnapshot] = field(default_factory=dict)
    _indices: dict[str, dict[int, np.ndarray]] = field(init=False, repr=False, default_factory=dict)

    def __post_init__(self) -> None:
        for name in SOURCE_NAMES:
            self._indices[name] = _index(getattr(self, name))

    def _rows(self, name: str, tic_id: int) -> pd.DataFrame:
        frame: pd.DataFrame = getattr(self, name)
        positions = self._indices[name].get(int(tic_id))
        if positions is None:
            return frame.iloc[0:0]
        return frame.iloc[positions]

    def toi_for(self, tic_id: int) -> pd.DataFrame:
        return self._rows("toi", tic_id)

    def ctoi_for(self, tic_id: int) -> pd.DataFrame:
        return self._rows("ctoi", tic_id)

    def nea_for(self, tic_id: int) -> pd.DataFrame:
        return self._rows("nea", tic_id)

    def eb_for(self, tic_id: int) -> pd.DataFrame:
        return self._rows("eb", tic_id)

    def tces_for(self, tic_id: int) -> pd.DataFrame:
        return self._rows("tce", tic_id)

    def provenance(self) -> dict[str, dict[str, Any]]:
        return {name: snapshot.as_dict() for name, snapshot in self.snapshots.items()}


def known_sources(
    cfg: SoloConfig,
    sector: int,
    *,
    refresh: bool = False,
    session: requests.Session | None = None,
    include: Sequence[str] = SOURCE_NAMES,
    accept_shrink: bool = False,
    max_stale_days: float | None = None,
    guard: DownloadSession | None = None,
) -> KnownSources:
    unknown = sorted(set(include) - set(SOURCE_NAMES))
    if unknown:
        raise ValueError(f"unknown known-source tables {unknown}; choose from {SOURCE_NAMES}")
    shared = session or new_session()
    options: dict[str, Any] = {
        "refresh": refresh,
        "session": shared,
        "accept_shrink": accept_shrink,
        "guard": guard,
    }
    frames: dict[str, pd.DataFrame] = {}
    stems: dict[str, tuple[str, float]] = {}
    if "toi" in include:
        frames["toi"] = toi_table(cfg, **options)
        stems["toi"] = ("toi", DEFAULT_MAX_AGE_DAYS)
    if "ctoi" in include:
        frames["ctoi"] = ctoi_table(cfg, **options)
        stems["ctoi"] = ("ctoi", DEFAULT_MAX_AGE_DAYS)
    if "nea" in include:
        frames["nea"] = nea_table(cfg, **options)
        stems["nea"] = ("nea", DEFAULT_MAX_AGE_DAYS)
    if "eb" in include:
        frames["eb"] = tess_eb_table(cfg, **options)
        stems["eb"] = ("tess_eb", DEFAULT_MAX_AGE_DAYS)
    if "tce" in include:
        frames["tce"] = spoc_tce_table(sector, cfg, **options)
        stems["tce"] = (f"spoc_tce_s{int(sector):04d}", TCE_MAX_AGE_DAYS)
    snapshots: dict[str, TableSnapshot] = {}
    for name, (stem, max_age) in stems.items():
        if name == "tce":
            snapshot = tce_snapshot(cfg, int(sector))
        else:
            snapshot = table_snapshot(cfg, stem, max_age_days=max_age)
        if snapshot is None:
            continue
        snapshots[name] = snapshot
        too_old = snapshot.age_days is None or (
            max_stale_days is not None and snapshot.age_days > max_stale_days
        )
        if max_stale_days is not None and snapshot.stale and too_old:
            raise TableError(
                f"{name}: table is stale beyond {max_stale_days:g} days ({snapshot.stale_reason})"
            )
        if snapshot.stale:
            log.warning("tables.snapshot_stale", table=name, reason=snapshot.stale_reason)
    return KnownSources(sector=int(sector), snapshots=snapshots, **frames)
