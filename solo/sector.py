from __future__ import annotations

import atexit
import contextlib
import json
import math
import os
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from solo.config import SoloConfig, load_config
from solo.data.bulk import (
    TWO_MINUTE_CADENCE_S,
    bulk_dir,
    download_file,
    looks_like_fits,
    new_session,
    sector_file_list,
)
from solo.data.cache import DataRootUnavailable, Manifest
from solo.data.guard import DownloadBlocked, DownloadSession, require_drive
from solo.data.header import target_from_header
from solo.ignore import load_ignore_list
from solo.io import RunDir, events_to_frame, vetting_to_frame, write_events, write_vetting
from solo.io.atomic import atomic_write_text, replace_with_retry, unique_tmp_path
from solo.jobs import ItemOutcome, JobItem, JobRunner, JobSummary
from solo.logging import get_logger
from solo.models import DetrendRecord, EventRecord, LightCurveRecord, TargetRecord, VettingResult
from solo.models.run import StageTiming
from solo.notify import notify
from solo.provenance import make_run_record, new_run_id, read_provenance, write_provenance
from solo.stages.s1_ingest import ingest_file
from solo.stages.s2_detrend.iterate import (
    _merge_duplicate_events,
    _rerank,
    _search_all_bands,
    search_with_iteration,
)
from solo.stages.s3_search.shapes import attach_level1
from solo.stages.s4_vetting.context import VetContext, detrend_for_event
from solo.stages.s4_vetting.tier0 import run_tier0

log = get_logger(__name__)

__all__ = [
    "JOB_ID",
    "PROCESS_ITEM_TIMEOUT_S",
    "STAR_SCHEMA",
    "DownloadPaused",
    "StarProducts",
    "analyze_star",
    "close_download_sessions",
    "collect_sector",
    "ensure_star_file",
    "evict_files",
    "inverted_events",
    "merge_and_rerank",
    "prepare_sector_run",
    "process_star",
    "run_sector",
    "star_directory",
]

JOB_ID = "sector"
JOB_STAGE = "sector"
WORKER = "solo.sector:process_star"
PROCESS_ITEM_TIMEOUT_S = 600.0
PROGRESS_EVERY_S = 15.0
ANNOUNCE_EVERY_S = 60.0
MILESTONES_PCT = (25, 50, 75)
MIN_STARS_FOR_ETA = 40
SPOC_AUTHOR = "SPOC"
TYPICAL_LC_BYTES = 2_000_000
INVERTED_PREFIX = "inv-"
ROW_CHUNK = 2000
ERROR_CHARS = 600
GB = 1.0e9
MB = 1.0e6

STAR_SCHEMA = pa.schema(
    [
        ("tic_id", pa.int64()),
        ("sector", pa.int64()),
        ("tmag", pa.float64()),
        ("camera", pa.int64()),
        ("ccd", pa.int64()),
        ("ra_deg", pa.float64()),
        ("dec_deg", pa.float64()),
        ("teff_k", pa.float64()),
        ("radius_rsun", pa.float64()),
        ("crowdsap", pa.float64()),
        ("n_cadences", pa.int64()),
        ("n_usable", pa.int64()),
        ("t_start", pa.float64()),
        ("t_end", pa.float64()),
        ("baseline_d", pa.float64()),
        ("cdpp_1h_ppm", pa.float64()),
        ("cdpp_6h_ppm", pa.float64()),
        ("red_noise_beta", pa.float64()),
        ("n_events", pa.int64()),
        ("n_above", pa.int64()),
        ("n_inverted", pa.int64()),
        ("n_inverted_above", pa.int64()),
        ("n_iterations", pa.int64()),
        ("converged", pa.bool_()),
        ("status", pa.string()),
        ("error", pa.string()),
        ("elapsed_s", pa.float64()),
        ("file_name", pa.string()),
        ("downloaded_bytes", pa.int64()),
    ]
)

_STATE_LOCK = threading.Lock()
_CONFIGS: dict[tuple[str, int], SoloConfig] = {}
_FILE_LISTS: dict[tuple[str, int], pd.DataFrame] = {}
_SESSIONS: dict[tuple[str, int], DownloadSession] = {}
_SESSION_STACK = contextlib.ExitStack()
_HINTS: dict[int, str] = {}
_EXIT_HOOK = [False]


class DownloadPaused(DataRootUnavailable):
    pass


@dataclass
class StarProducts:
    lc: LightCurveRecord
    detrends: list[DetrendRecord]
    events: list[EventRecord]
    target: TargetRecord
    n_iterations: int
    converged: bool
    timings: dict[str, float]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _integer(value: Any) -> int | None:
    number = _number(value)
    return None if number is None else int(number)


def _first[T](*values: T | None) -> T | None:
    for value in values:
        if value is not None:
            return value
    return None


def _short(text: str) -> str:
    return text if len(text) <= ERROR_CHARS else "..." + text[-(ERROR_CHARS - 3) :]


def _resume_hint(sector: int, run_id: str | None = None) -> str:
    if run_id:
        return f"uv run solo sector --sector {sector} --run-id {run_id} --resume"
    return f"uv run solo sector --sector {sector}"


def star_directory(cfg: SoloConfig, sector: int) -> Path:
    return cfg.data.root / "cache" / "bulk" / f"s{sector:04d}"


def merge_and_rerank(events: list[EventRecord], cfg: SoloConfig | None = None) -> list[EventRecord]:
    return _rerank(_merge_duplicate_events(events, cfg))


def _attach_level1_above(
    events: list[EventRecord],
    lc: LightCurveRecord,
    detrends: list[DetrendRecord],
    cfg: SoloConfig,
) -> list[EventRecord]:
    above = [event for event in events if event.above_threshold]
    if not above or not detrends:
        return events
    upgraded = {event.event_id: event for event in attach_level1(above, lc, detrends, cfg)}
    return [upgraded.get(event.event_id, event) for event in events]


def analyze_star(
    fits_path: Path, cfg: SoloConfig, *, run_id: str = "", level1: bool = True
) -> StarProducts:
    path = Path(fits_path)
    timings: dict[str, float] = {}
    mark = time.perf_counter()
    lc = ingest_file(path, cfg)
    timings["ingest"] = time.perf_counter() - mark
    mark = time.perf_counter()
    target = target_from_header(path)
    timings["header"] = time.perf_counter() - mark
    if lc.n_usable == 0:
        log.warning("sector.no_usable_cadences", tic_id=lc.tic_id, sector=lc.sector)
        return StarProducts(lc, [], [], target, 0, False, timings)
    mark = time.perf_counter()
    result = search_with_iteration(lc, cfg, run_id=run_id)
    timings["search"] = time.perf_counter() - mark
    events = result.events
    if level1:
        mark = time.perf_counter()
        events = _attach_level1_above(events, lc, result.detrends, cfg)
        timings["level1"] = time.perf_counter() - mark
    return StarProducts(
        lc, result.detrends, events, target, result.n_iterations, result.converged, timings
    )


def inverted_events(
    lc: LightCurveRecord,
    detrends: list[DetrendRecord],
    cfg: SoloConfig,
    *,
    run_id: str = "",
) -> list[EventRecord]:
    if not detrends:
        return []
    flipped: list[DetrendRecord] = []
    for det in detrends:
        valid = det.usable & np.isfinite(det.flux_flat)
        if not valid.any():
            flipped.append(det)
            continue
        centre = float(np.median(det.flux_flat[valid]))
        flipped.append(det.model_copy(update={"flux_flat": 2.0 * centre - det.flux_flat}))
    iteration = max(det.iteration for det in detrends)
    raw = _search_all_bands(lc, flipped, cfg, run_id=run_id, iteration=iteration)
    return [
        event.model_copy(update={"event_id": f"{INVERTED_PREFIX}{event.event_id}"})
        for event in merge_and_rerank(raw, cfg)
    ]


def _config_for(params: dict[str, Any]) -> SoloConfig:
    path = Path(str(params["config_path"]))
    key = (str(path), path.stat().st_mtime_ns)
    with _STATE_LOCK:
        cfg = _CONFIGS.get(key)
        if cfg is None:
            cfg = load_config(path)
            _CONFIGS.clear()
            _CONFIGS[key] = cfg
    return cfg


def _file_row(tic_id: int, sector: int, cfg: SoloConfig) -> tuple[str, str]:
    key = (str(cfg.data.root), sector)
    with _STATE_LOCK:
        frame = _FILE_LISTS.get(key)
    if frame is None:
        files = sector_file_list(sector, cfg)
        frame = files.drop_duplicates("tic_id").set_index("tic_id")[["file_name", "url"]]
        with _STATE_LOCK:
            _FILE_LISTS[key] = frame
    if tic_id not in frame.index:
        raise LookupError(f"TIC {tic_id} is not listed in the Sector {sector} bulk script")
    row = frame.loc[tic_id]
    return str(row["file_name"]), str(row["url"])


def close_download_sessions() -> None:
    with _STATE_LOCK:
        _SESSIONS.clear()
        stack = _SESSION_STACK.pop_all()
    try:
        stack.close()
    except Exception as exc:
        log.warning("sector.session_close_failed", error=f"{type(exc).__name__}: {exc}")


def _hint_for(sector: int) -> str:
    with _STATE_LOCK:
        return _HINTS.get(sector) or _resume_hint(sector)


def _download_session(cfg: SoloConfig, sector: int) -> DownloadSession:
    key = (str(cfg.data.root), sector)
    with _STATE_LOCK:
        session = _SESSIONS.get(key)
        if session is None:
            session = DownloadSession(
                cfg,
                f"Sector {sector} light curves",
                explicit=False,
                resume_hint=_HINTS.get(sector) or _resume_hint(sector),
            )
            _SESSIONS[key] = session
            _SESSION_STACK.enter_context(session)
            if not _EXIT_HOOK[0]:
                _EXIT_HOOK[0] = True
                atexit.register(close_download_sessions)
    return session


def _register_file(
    manifest: Manifest, path: Path, url: str | None, tic_id: int, sector: int, *, on_demand: bool
) -> bool:
    try:
        manifest.register(
            path,
            source="MAST",
            url=url,
            tic_id=tic_id,
            sector=sector,
            author=SPOC_AUTHOR,
            cadence_s=TWO_MINUTE_CADENCE_S,
            product="lc",
            meta={"on_demand": True} if on_demand else {"adopted": True},
        )
    except (OSError, DataRootUnavailable) as exc:
        log.error("sector.unregistered", file=path.name, error=f"{type(exc).__name__}: {exc}")
        return False
    return True


def ensure_star_file(
    tic_id: int,
    sector: int,
    cfg: SoloConfig,
    manifest: Manifest | None = None,
    *,
    file_name: str | None = None,
    url: str | None = None,
) -> Path:
    tic_id, sector = int(tic_id), int(sector)
    directory = star_directory(cfg, sector)
    if manifest is not None:
        entry = manifest.lookup(
            tic_id=tic_id,
            sector=sector,
            author=SPOC_AUTHOR,
            cadence_s=TWO_MINUTE_CADENCE_S,
            product="lc",
        )
        if entry is not None:
            return Path(entry.path)
    if file_name:
        candidate = directory / file_name
        if candidate.is_file():
            if manifest is None:
                return candidate
            if looks_like_fits(candidate):
                _register_file(manifest, candidate, url, tic_id, sector, on_demand=False)
                return candidate
    action = f"download the TIC {tic_id} Sector {sector} light curve"
    require_drive(cfg, action=action, resume_hint=_hint_for(sector))
    if not cfg.data.fetch_missing:
        raise FileNotFoundError(
            f"the Sector {sector} light curve of TIC {tic_id} is not on disk and "
            f"data.fetch_missing is false; fetch it with: uv run solo fetch --sector {sector}"
        )
    name, link = (file_name, url) if file_name and url else _file_row(tic_id, sector, cfg)
    session = _download_session(cfg, sector)
    session.allow(TYPICAL_LC_BYTES)
    destination = bulk_dir(cfg, sector) / name
    http = new_session()
    try:
        size = download_file(
            http,
            link,
            destination,
            retry_max=cfg.data.retry_max,
            retry_base_s=cfg.data.retry_base_s,
        )
    finally:
        http.close()
    session.record(size)
    if manifest is not None:
        _register_file(manifest, destination, link, tic_id, sector, on_demand=True)
    else:
        with Manifest(cfg.data.root) as opened:
            _register_file(opened, destination, link, tic_id, sector, on_demand=True)
    log.info("sector.file_fetched", tic_id=tic_id, sector=sector, file=name, bytes=size)
    return destination


def _unlink(path: Path) -> bool:
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    except OSError as exc:
        log.warning("sector.evict_failed", file=path.name, error=str(exc))
        return False
    return True


def _cache_files(cfg: SoloConfig) -> Iterator[tuple[Path, int, float]]:
    for sub in ("bulk", "tpf"):
        base = cfg.data.root / "cache" / sub
        try:
            groups = [entry.path for entry in os.scandir(base) if entry.is_dir()]
        except OSError:
            continue
        for group in groups:
            try:
                with os.scandir(group) as entries:
                    for entry in entries:
                        if not entry.name.endswith(".fits"):
                            continue
                        stat = entry.stat()
                        yield Path(entry.path), stat.st_size, max(stat.st_atime, stat.st_mtime)
            except OSError as exc:
                log.warning("sector.cache_scan_failed", path=str(group), error=str(exc))


def evict_files(
    cfg: SoloConfig,
    *,
    used: Path | None = None,
    protect: Collection[Path] = (),
    trim: bool = True,
) -> list[Path]:
    keep = {os.path.normcase(os.path.abspath(path)) for path in protect}
    removed: list[Path] = []
    if (
        cfg.data.evict_after_use
        and used is not None
        and os.path.normcase(os.path.abspath(used)) not in keep
        and _unlink(Path(used))
    ):
        removed.append(Path(used))
    limit_gb = cfg.data.max_cache_gb
    if trim and limit_gb is not None:
        files = sorted(_cache_files(cfg), key=lambda item: item[2])
        total = sum(size for _, size, _ in files)
        budget = int(limit_gb * GB)
        for path, size, _ in files:
            if total <= budget:
                break
            if os.path.normcase(os.path.abspath(path)) in keep:
                continue
            if _unlink(path):
                total -= size
                removed.append(path)
    if removed:
        log.info("sector.evicted", n_files=len(removed))
    return removed


def _star_path(item: JobItem, cfg: SoloConfig) -> tuple[Path, int]:
    payload = item.payload
    declared = str(payload.get("file") or "")
    name = str(payload.get("file_name") or (Path(declared).name if declared else ""))
    candidates = []
    if declared:
        candidates.append(Path(declared))
    if name:
        candidates.append(star_directory(cfg, item.sector) / name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate, 0
    fetched = ensure_star_file(
        item.tic_id,
        item.sector,
        cfg,
        file_name=name or None,
        url=str(payload["url"]) if payload.get("url") else None,
    )
    return fetched, fetched.stat().st_size


def _keep_event(event: EventRecord, floor: float) -> bool:
    return event.above_threshold or event.snr_emp >= floor


def _star_row(
    item: JobItem,
    path: Path,
    products: StarProducts,
    *,
    status: str,
    error: str,
    n_events: int,
    n_above: int,
    n_inverted: int,
    n_inverted_above: int,
    downloaded: int,
    elapsed_s: float,
) -> dict[str, Any]:
    lc, target, payload = products.lc, products.target, item.payload
    usable_times = lc.time[lc.usable]
    t_start = float(usable_times[0]) if usable_times.size else None
    t_end = float(usable_times[-1]) if usable_times.size else None
    first = products.detrends[0] if products.detrends else None
    meta = lc.meta
    return {
        "tic_id": int(item.tic_id),
        "sector": int(item.sector),
        "tmag": _first(_number(payload.get("tmag")), _number(meta.get("TESSMAG")), target.tmag),
        "camera": _first(_integer(payload.get("camera")), _integer(meta.get("CAMERA"))),
        "ccd": _first(_integer(payload.get("ccd")), _integer(meta.get("CCD"))),
        "ra_deg": target.ra_deg,
        "dec_deg": target.dec_deg,
        "teff_k": target.teff_k,
        "radius_rsun": target.radius_rsun,
        "crowdsap": _number(meta.get("CROWDSAP")),
        "n_cadences": int(lc.time.size),
        "n_usable": int(lc.n_usable),
        "t_start": t_start,
        "t_end": t_end,
        "baseline_d": None if t_start is None or t_end is None else t_end - t_start,
        "cdpp_1h_ppm": _number(first.cdpp_ppm.get("1.0")) if first else None,
        "cdpp_6h_ppm": _number(first.cdpp_ppm.get("6.0")) if first else None,
        "red_noise_beta": _number(first.red_noise_beta) if first else None,
        "n_events": n_events,
        "n_above": n_above,
        "n_inverted": n_inverted,
        "n_inverted_above": n_inverted_above,
        "n_iterations": int(products.n_iterations),
        "converged": bool(products.converged),
        "status": status,
        "error": error,
        "elapsed_s": round(elapsed_s, 3),
        "file_name": path.name,
        "downloaded_bytes": int(downloaded),
    }


def _tier0_results(products: StarProducts, cfg: SoloConfig) -> list[VettingResult]:
    results: list[VettingResult] = []
    for event in products.events:
        if not event.above_threshold:
            continue
        ctx = VetContext(
            event=event,
            lc=products.lc,
            det=detrend_for_event(event, products.detrends),
            target=products.target,
            cfg=cfg,
            star_events=list(products.events),
            detrends=products.detrends,
        )
        results.extend(run_tier0(ctx))
    return results


def _process(item: JobItem, cfg: SoloConfig, run_id: str) -> dict[str, Any]:
    started = time.perf_counter()
    timings: dict[str, float] = {}
    mark = time.perf_counter()
    path, downloaded = _star_path(item, cfg)
    timings["locate"] = time.perf_counter() - mark
    products = analyze_star(path, cfg, run_id=run_id)
    timings.update(products.timings)
    floor = min(cfg.calibration.snr_grid)
    if products.lc.n_usable == 0:
        row = _star_row(
            item,
            path,
            products,
            status="no_data",
            error="no usable cadences",
            n_events=0,
            n_above=0,
            n_inverted=0,
            n_inverted_above=0,
            downloaded=downloaded,
            elapsed_s=time.perf_counter() - started,
        )
        return {"star": row, "events": [], "inverted": [], "tier0": [], "timings": timings}
    mark = time.perf_counter()
    inverted = inverted_events(products.lc, products.detrends, cfg, run_id=run_id)
    timings["inverted"] = time.perf_counter() - mark
    mark = time.perf_counter()
    tier0 = _tier0_results(products, cfg)
    timings["tier0"] = time.perf_counter() - mark
    kept = [event for event in products.events if _keep_event(event, floor)]
    kept_inverted = [event for event in inverted if _keep_event(event, floor)]
    if cfg.data.evict_after_use:
        evict_files(cfg, used=path, trim=False)
    timings["total"] = time.perf_counter() - started
    row = _star_row(
        item,
        path,
        products,
        status="ok",
        error="",
        n_events=len(kept),
        n_above=sum(1 for event in kept if event.above_threshold),
        n_inverted=len(kept_inverted),
        n_inverted_above=sum(1 for event in kept_inverted if event.above_threshold),
        downloaded=downloaded,
        elapsed_s=timings["total"],
    )
    return {
        "star": row,
        "events": [event.model_dump(mode="json") for event in kept],
        "inverted": [event.model_dump(mode="json") for event in kept_inverted],
        "tier0": [result.model_dump(mode="json") for result in tier0],
        "timings": {name: round(value, 4) for name, value in timings.items()},
    }


def process_star(item: JobItem, params: dict[str, Any]) -> ItemOutcome:
    cfg = _config_for(params)
    run_id = str(params.get("run_id", ""))
    with _STATE_LOCK:
        _HINTS[item.sector] = _resume_hint(item.sector, run_id or None)
    try:
        result = _process(item, cfg, run_id)
    except DataRootUnavailable:
        raise
    except DownloadBlocked as exc:
        raise DownloadPaused(str(exc)) from exc
    except Exception as exc:
        require_drive(
            cfg,
            action="read the light curves",
            resume_hint=_resume_hint(item.sector, run_id),
            quiet=True,
        )
        log.warning(
            "sector.star_failed",
            tic_id=item.tic_id,
            sector=item.sector,
            error=f"{type(exc).__name__}: {exc}",
        )
        return ItemOutcome(status="failed", error="".join(traceback.format_exception(exc)))
    return ItemOutcome(status="done", result=result)


@dataclass
class _Plan:
    items: list[JobItem]
    ready_paths: list[Path]
    n_on_disk: int = 0
    n_adopted: int = 0
    n_to_fetch: int = 0
    n_unavailable: int = 0
    n_over_ceiling: int = 0
    n_ignored: int = 0


def _filter_rows(
    files: pd.DataFrame, tmag_max: float | None, tics: Sequence[int] | None
) -> pd.DataFrame:
    frame = files
    if tics is not None:
        wanted = {int(tic) for tic in tics}
        missing = sorted(wanted - set(frame["tic_id"].astype("int64").tolist()))
        if missing:
            log.warning("sector.tics_not_listed", n=len(missing), tics=missing[:20])
        frame = frame[frame["tic_id"].isin(wanted)]
    if tmag_max is not None:
        frame = frame[frame["tmag"] <= tmag_max]
    return frame


def _payload(row: dict[Any, Any], path: Path) -> dict[str, Any]:
    return {
        "file": str(path),
        "file_name": str(row["file_name"]),
        "url": str(row["url"]),
        "tmag": _number(row.get("tmag")),
        "camera": _integer(row.get("camera")),
        "ccd": _integer(row.get("ccd")),
    }


def _plan_items(
    frame: pd.DataFrame,
    sector: int,
    cfg: SoloConfig,
    manifest: Manifest,
    limit: int | None,
) -> _Plan:
    directory = star_directory(cfg, sector)
    plan = _Plan(items=[], ready_paths=[])
    skip = load_ignore_list(cfg.data.root)
    if skip:
        keep = ~frame["tic_id"].astype(int).isin(skip)
        plan.n_ignored = int((~keep).sum())
        frame = frame[keep]
    ceiling = float(cfg.data.max_auto_download_gb) * GB
    for row in frame.to_dict("records"):
        if limit is not None and len(plan.items) >= limit:
            break
        tic_id = int(row["tic_id"])
        destination = directory / str(row["file_name"])
        path: Path | None = None
        if destination.is_file():
            entry = manifest.lookup(
                tic_id=tic_id,
                sector=sector,
                author=SPOC_AUTHOR,
                cadence_s=TWO_MINUTE_CADENCE_S,
                product="lc",
            )
            if entry is not None:
                path = Path(entry.path)
                plan.n_on_disk += 1
            elif looks_like_fits(destination):
                _register_file(
                    manifest, destination, str(row["url"]), tic_id, sector, on_demand=False
                )
                path = destination
                plan.n_adopted += 1
        if path is not None:
            plan.items.append(JobItem(tic_id, sector, _payload(row, path)))
            plan.ready_paths.append(path)
            continue
        if not cfg.data.fetch_missing:
            plan.n_unavailable += 1
        elif (plan.n_to_fetch + 1) * TYPICAL_LC_BYTES > ceiling:
            plan.n_over_ceiling += 1
        else:
            plan.n_to_fetch += 1
            plan.items.append(JobItem(tic_id, sector, _payload(row, destination)))
    return plan


def _write_json(path: Path, data: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(data, indent=2, default=str) + "\n")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _update_sector_json(run_dir: RunDir, fields: dict[str, Any]) -> dict[str, Any]:
    data = _read_json(run_dir.sector_path)
    data.update(fields)
    _write_json(run_dir.sector_path, data)
    return data


def _write_manifest_subset(manifest: Manifest, run_dir: RunDir, paths: Sequence[Path]) -> None:
    subset = manifest.subset(paths)
    tmp = unique_tmp_path(run_dir.manifest_subset_path)
    try:
        subset.to_parquet(tmp, index=False)
        replace_with_retry(tmp, run_dir.manifest_subset_path)
    finally:
        tmp.unlink(missing_ok=True)


def prepare_sector_run(
    sector: int,
    cfg: SoloConfig,
    *,
    run_id: str | None = None,
    tmag_max: float | None = None,
    limit: int | None = None,
    tics: Sequence[int] | None = None,
    command: str = "",
) -> tuple[RunDir, str, int]:
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")
    rid = run_id or new_run_id()
    located = RunDir.locate(cfg.data.root, rid)
    require_drive(cfg, action=f"prepare the Sector {sector} run", resume_hint=_resume_hint(sector))
    if located.sector_path.exists():
        raise FileExistsError(
            f"run {rid} already holds a prepared Sector run at {located.root}; "
            "resume it or choose another run id"
        )
    started_at = _utc_now()
    files = sector_file_list(sector, cfg)
    frame = _filter_rows(files, tmag_max, tics)
    with Manifest(cfg.data.root) as manifest:
        plan = _plan_items(frame, sector, cfg, manifest, limit)
        run_dir = RunDir.create(cfg.data.root, rid)
        text = command or _default_command(sector, tmag_max, limit, tics)
        record = make_run_record(cfg, text, rid)
        record.data_manifest_path = str(run_dir.manifest_subset_path)
        write_provenance(record, run_dir)
        _write_manifest_subset(manifest, run_dir, plan.ready_paths)
    params = {
        "run_root": str(run_dir.root),
        "config_path": str(run_dir.config_path),
        "run_id": rid,
    }
    with JobRunner(run_dir.jobs_path) as runner:
        job_id = runner.submit(JOB_STAGE, plan.items, WORKER, params, job_id=JOB_ID)
    fetch_mb = plan.n_to_fetch * TYPICAL_LC_BYTES / MB
    _write_json(
        run_dir.sector_path,
        {
            "sector": sector,
            "run_id": rid,
            "command": text,
            "tmag_max": tmag_max,
            "limit": limit,
            "n_tics_requested": None if tics is None else len(set(tics)),
            "n_items": len(plan.items),
            "n_on_disk": plan.n_on_disk,
            "n_adopted": plan.n_adopted,
            "n_to_fetch": plan.n_to_fetch,
            "fetch_estimate_mb": round(fetch_mb, 1),
            "n_unavailable": plan.n_unavailable,
            "n_over_ceiling": plan.n_over_ceiling,
            "n_ignored": plan.n_ignored,
            "started_at": started_at,
            "finished_at": None,
        },
    )
    log.info(
        "sector.prepared",
        run_id=rid,
        sector=sector,
        n_items=len(plan.items),
        n_on_disk=plan.n_on_disk,
        n_adopted=plan.n_adopted,
        n_to_fetch=plan.n_to_fetch,
        fetch_estimate_mb=round(fetch_mb, 1),
        n_unavailable=plan.n_unavailable,
        n_over_ceiling=plan.n_over_ceiling,
        n_ignored=plan.n_ignored,
    )
    if plan.n_unavailable:
        log.warning(
            "sector.files_missing",
            n=plan.n_unavailable,
            hint=f"uv run solo fetch --sector {sector}",
        )
    if plan.n_over_ceiling:
        limit_gb = float(cfg.data.max_auto_download_gb)
        command_hint = f"uv run solo fetch --sector {sector}"
        log.warning(
            "sector.fetch_over_ceiling",
            n=plan.n_over_ceiling,
            limit_gb=limit_gb,
            hint=command_hint,
        )
        notify(
            cfg,
            "download_blocked",
            "Automatic download limit reached",
            f"{plan.n_over_ceiling:,} Sector {sector} light curves are not on disk and fetching "
            f"them would exceed the automatic download limit of {limit_gb:.1f} GB "
            f"(data.max_auto_download_gb), so they were left out of run {rid}. Fetch them with: "
            f"{command_hint}, or raise the limit and prepare the run again.",
            level="action_needed",
            run_id=rid,
            sector=sector,
            n_left_out=plan.n_over_ceiling,
            limit_gb=limit_gb,
        )
    return run_dir, job_id, len(plan.items)


def _default_command(
    sector: int, tmag_max: float | None, limit: int | None, tics: Sequence[int] | None
) -> str:
    parts = [f"solo sector --sector {sector}"]
    if tmag_max is not None:
        parts.append(f"--tmag-max {tmag_max:g}")
    if limit is not None:
        parts.append(f"--limit {limit}")
    for tic in tics or ():
        parts.append(f"--tic {int(tic)}")
    return " ".join(parts)


class _TableSink:
    def __init__(
        self, path: Path, schema: pa.Schema, build: Callable[[list[Any]], pa.Table], chunk: int
    ) -> None:
        self.path = Path(path)
        self.tmp = unique_tmp_path(self.path)
        self.build = build
        self.chunk = max(1, chunk)
        self.buffer: list[Any] = []
        self.rows = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = pq.ParquetWriter(str(self.tmp), schema)

    def add(self, item: Any) -> None:
        self.buffer.append(item)
        if len(self.buffer) >= self.chunk:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        self.writer.write_table(self.build(self.buffer))
        self.rows += len(self.buffer)
        self.buffer = []

    def commit(self) -> int:
        self.flush()
        self.writer.close()
        replace_with_retry(self.tmp, self.path)
        return self.rows

    def abort(self) -> None:
        with contextlib.suppress(Exception):
            self.writer.close()
        self.tmp.unlink(missing_ok=True)


def _probe_schema(directory: Path, write: Callable[[Path], None]) -> pa.Schema:
    probe = directory / f"schema-probe.{os.getpid()}.parquet"
    try:
        write(probe)
        return pq.read_schema(str(probe))
    finally:
        probe.unlink(missing_ok=True)


def _event_sink(path: Path, run_id: str, chunk: int) -> _TableSink:
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        schema = _probe_schema(Path(scratch), lambda p: write_events([], p, run_id=run_id))

    def build(events: list[Any]) -> pa.Table:
        return pa.Table.from_pandas(events_to_frame(events), schema=schema, preserve_index=False)

    return _TableSink(path, schema, build, chunk)


def _vetting_sink(path: Path, chunk: int) -> _TableSink:
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        schema = _probe_schema(Path(scratch), lambda p: write_vetting([], p))

    def build(results: list[Any]) -> pa.Table:
        return pa.Table.from_pandas(vetting_to_frame(results), schema=schema, preserve_index=False)

    return _TableSink(path, schema, build, chunk)


def _star_sink(path: Path, chunk: int) -> _TableSink:
    def build(rows: list[Any]) -> pa.Table:
        return pa.Table.from_pylist(rows, schema=STAR_SCHEMA)

    return _TableSink(path, STAR_SCHEMA, build, chunk)


def _failed_row(tic_id: int, sector: int, error: str) -> dict[str, Any]:
    row: dict[str, Any] = dict.fromkeys(STAR_SCHEMA.names)
    row.update(
        tic_id=tic_id,
        sector=sector,
        status="failed",
        error=_short(error.strip().splitlines()[-1] if error.strip() else "failed"),
    )
    return row


def _refresh_subset(run_dir: RunDir, cfg: SoloConfig, names: Sequence[tuple[int, str]]) -> None:
    try:
        with Manifest(cfg.data.root) as manifest:
            paths = [star_directory(cfg, sector) / name for sector, name in names]
            _write_manifest_subset(manifest, run_dir, paths)
    except (OSError, DataRootUnavailable) as exc:
        log.warning("sector.subset_refresh_failed", error=f"{type(exc).__name__}: {exc}")


def collect_sector(run_dir: RunDir, cfg: SoloConfig, job_id: str = JOB_ID) -> dict[str, int]:
    counts = dict.fromkeys(
        (
            "n_items",
            "n_done",
            "n_failed",
            "n_pending",
            "n_ok",
            "n_no_data",
            "n_stars",
            "n_events",
            "n_above",
            "n_inverted",
            "n_inverted_above",
            "n_tier0",
            "n_downloaded",
            "n_bad_rows",
        ),
        0,
    )
    stage_seconds: dict[str, float] = {}
    file_names: list[tuple[int, str]] = []
    run_id = run_dir.run_id
    sinks: list[_TableSink] = []
    try:
        events_sink = _event_sink(run_dir.events_path, run_id, ROW_CHUNK)
        sinks.append(events_sink)
        inverted_sink = _event_sink(run_dir.events_inverted_path, run_id, ROW_CHUNK)
        sinks.append(inverted_sink)
        tier0_sink = _vetting_sink(run_dir.tier0_path, ROW_CHUNK)
        sinks.append(tier0_sink)
        star_sink = _star_sink(run_dir.stars_path, ROW_CHUNK)
        sinks.append(star_sink)
        with JobRunner(run_dir.jobs_path) as runner:
            summary = runner.status(job_id)
            for tic_id, sector, result in runner.results(job_id):
                _collect_result(
                    tic_id,
                    sector,
                    result,
                    counts,
                    stage_seconds,
                    file_names,
                    events_sink,
                    inverted_sink,
                    tier0_sink,
                    star_sink,
                )
            failures = runner.failures(job_id)
        for tic_id, sector, error in failures:
            star_sink.add(_failed_row(tic_id, sector, error))
            counts["n_failed"] += 1
        counts["n_stars"] = star_sink.commit()
        events_sink.commit()
        inverted_sink.commit()
        tier0_sink.commit()
    except BaseException:
        for sink in sinks:
            sink.abort()
        raise
    counts["n_items"] = summary.total
    counts["n_done"] = summary.done
    counts["n_pending"] = summary.pending + summary.running
    if counts["n_downloaded"]:
        _refresh_subset(run_dir, cfg, file_names)
    finished = _utc_now() if counts["n_pending"] == 0 else None
    _update_sector_json(
        run_dir,
        {
            "counts": counts,
            "stage_seconds": {name: round(value, 2) for name, value in stage_seconds.items()},
            "compute_s": round(summary.compute_s, 1),
            "finished_at": finished,
        },
    )
    log.info("sector.collected", run_id=run_id, **counts)
    return counts


def _collect_result(
    tic_id: int,
    sector: int,
    result: dict[str, Any],
    counts: dict[str, int],
    stage_seconds: dict[str, float],
    file_names: list[tuple[int, str]],
    events_sink: _TableSink,
    inverted_sink: _TableSink,
    tier0_sink: _TableSink,
    star_sink: _TableSink,
) -> None:
    star = result.get("star")
    if not isinstance(star, dict):
        counts["n_bad_rows"] += 1
        log.warning("sector.result_without_star", tic_id=tic_id, sector=sector)
        return
    star_sink.add(star)
    counts["n_ok" if star.get("status") == "ok" else "n_no_data"] += 1
    name = star.get("file_name")
    if name:
        file_names.append((sector, str(name)))
    if star.get("downloaded_bytes"):
        counts["n_downloaded"] += 1
    for stage, seconds in (result.get("timings") or {}).items():
        stage_seconds[stage] = stage_seconds.get(stage, 0.0) + float(seconds)
    for key, sink, model in (
        ("events", events_sink, EventRecord),
        ("inverted", inverted_sink, EventRecord),
        ("tier0", tier0_sink, VettingResult),
    ):
        for raw in result.get(key) or []:
            try:
                sink.add(model.model_validate(raw))
            except ValueError as exc:
                counts["n_bad_rows"] += 1
                log.warning("sector.bad_row", tic_id=tic_id, kind=key, error=str(exc)[:200])
                continue
            if key == "events":
                counts["n_events"] += 1
                counts["n_above"] += int(bool(raw.get("above_threshold")))
            elif key == "inverted":
                counts["n_inverted"] += 1
                counts["n_inverted_above"] += int(bool(raw.get("above_threshold")))
            else:
                counts["n_tier0"] += 1


def english_duration(minutes: float) -> str:
    total = round(minutes)
    if total < 1:
        return "less than a minute"
    hours, mins = divmod(total, 60)
    if hours == 0:
        return f"{mins} min"
    if mins == 0:
        return f"{hours} h"
    return f"{hours} h {mins} min"


def progress_sentence(
    sector: int,
    summary: JobSummary,
    *,
    finished_this_call: int,
    elapsed_s: float,
    clock: datetime | None = None,
) -> str:
    total = summary.done + summary.failed + summary.skipped + summary.pending + summary.running
    done = summary.done + summary.skipped
    pct = int(100 * done / total) if total else 100
    stamp = (clock or datetime.now()).strftime("%H:%M")
    head = f"[{stamp}] Searching Sector {sector}: {done:,} of {total:,} stars done ({pct}%)."
    remaining = summary.pending + summary.running
    per_min = finished_this_call * 60.0 / elapsed_s if elapsed_s > 0 else 0.0
    if remaining == 0:
        tail = "All stars are finished."
    elif finished_this_call >= MIN_STARS_FOR_ETA and per_min > 0:
        eta_min = remaining / per_min
        tail = (
            "Less than a minute left."
            if eta_min < 1
            else f"About {english_duration(eta_min)} left."
        )
    else:
        tail = "Still working out how long it will take."
    if summary.failed:
        noun = "star" if summary.failed == 1 else "stars"
        problems = (
            f"{summary.failed:,} {noun} hit a problem and will be retried or listed at the end."
        )
    else:
        problems = "No problems so far."
    return f"{head} {tail} {problems}"


def _progress_reporter(
    sector: int,
    baseline: int,
    started: float,
    cfg: SoloConfig | None = None,
    announce: Callable[[str], None] | None = None,
) -> Callable[[JobSummary], None]:
    last_announce = [-ANNOUNCE_EVERY_S]
    milestone = [0]
    failed_notified = [0]

    def report(summary: JobSummary) -> None:
        finished = summary.done + summary.failed + summary.skipped - baseline
        elapsed = max(time.monotonic() - started, 1e-9)
        per_min = finished * 60.0 / elapsed
        remaining = summary.pending + summary.running
        eta_min = round(remaining / per_min, 1) if per_min > 0 and remaining else None
        log.info(
            "sector.progress",
            sector=sector,
            done=summary.done,
            failed=summary.failed,
            pending=summary.pending,
            running=summary.running,
            items_per_min=round(per_min, 2),
            eta_min=eta_min,
        )
        sentence = progress_sentence(
            sector, summary, finished_this_call=finished, elapsed_s=elapsed
        )
        total = summary.done + summary.failed + summary.skipped + summary.pending + summary.running
        pct = int(100 * (summary.done + summary.skipped) / total) if total else 100
        if announce is not None and elapsed - last_announce[0] >= ANNOUNCE_EVERY_S:
            last_announce[0] = elapsed
            announce(sentence)
        if cfg is None:
            return
        while milestone[0] < len(MILESTONES_PCT) and pct >= MILESTONES_PCT[milestone[0]]:
            mark = MILESTONES_PCT[milestone[0]]
            milestone[0] += 1
            notify(
                cfg,
                "sector_progress",
                f"Sector {sector} search is {mark}% done",
                sentence,
                sector=sector,
                percent=mark,
            )
        if summary.failed > failed_notified[0] and summary.failed >= 5:
            failed_notified[0] = summary.failed
            notify(
                cfg,
                "sector_problems",
                f"Sector {sector} search: {summary.failed} stars had problems",
                "SOLO will retry them and list any that still fail at the end. "
                "The search keeps running.",
                level="action_needed",
                sector=sector,
                failed=summary.failed,
            )

    return report


def _stage_status(summary: JobSummary) -> Literal["running", "done", "failed"]:
    if summary.pending + summary.running:
        return "running"
    return "failed" if summary.failed and not summary.done else "done"


def _finish_provenance(run_dir: RunDir, started_at: datetime, summary: JobSummary) -> None:
    try:
        record = read_provenance(run_dir)
        status = _stage_status(summary)
        record.stages.append(
            StageTiming(
                stage=JOB_STAGE,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                n_items=summary.done + summary.failed,
                status=status,
            )
        )
        if status != "running":
            record.status = status
        write_provenance(record, run_dir)
    except (OSError, ValueError) as exc:
        log.warning("sector.provenance_update_failed", error=f"{type(exc).__name__}: {exc}")


def _protected_files(runner: JobRunner, cfg: SoloConfig, sector: int) -> list[Path]:
    protected: list[Path] = []
    for tic_id, failed_sector, _ in runner.failures(JOB_ID):
        try:
            name, _ = _file_row(tic_id, failed_sector, cfg)
        except (LookupError, OSError, ValueError):
            continue
        protected.append(star_directory(cfg, failed_sector) / name)
    return protected


def run_sector(
    sector: int,
    cfg: SoloConfig,
    *,
    run_id: str | None = None,
    tmag_max: float | None = None,
    limit: int | None = None,
    tics: Sequence[int] | None = None,
    workers: int | None = None,
    resume: bool = False,
    item_timeout_s: float | None = PROCESS_ITEM_TIMEOUT_S,
    announce: Callable[[str], None] | None = None,
) -> RunDir:
    n_workers = workers if workers is not None else cfg.compute.resolved_workers()
    started_at = datetime.now(UTC)
    if resume:
        if not run_id:
            raise ValueError("resuming a Sector run needs its run id")
        require_drive(
            cfg,
            action=f"resume the Sector {sector} run",
            resume_hint=_resume_hint(sector, run_id),
        )
        run_dir = RunDir.open(cfg.data.root, run_id)
        recorded = _read_json(run_dir.sector_path).get("sector")
        if recorded is not None and int(recorded) != int(sector):
            raise ValueError(f"run {run_id} belongs to Sector {recorded}, not Sector {sector}")
        job_id = JOB_ID
    else:
        run_dir, job_id, n_items = prepare_sector_run(
            sector, cfg, run_id=run_id, tmag_max=tmag_max, limit=limit, tics=tics
        )
        log.info("sector.run_start", run_id=run_dir.run_id, n_items=n_items, workers=n_workers)
    with JobRunner(
        run_dir.jobs_path,
        workers=n_workers,
        max_attempts=2,
        numba_threads_per_worker=1,
        item_timeout_s=item_timeout_s,
    ) as runner:
        before = runner.status(job_id)
        report = _progress_reporter(
            sector,
            before.done + before.failed + before.skipped,
            time.monotonic(),
            cfg,
            announce,
        )
        wall_started = time.monotonic()
        if resume:
            summary = runner.resume(job_id, progress=report, progress_every_s=PROGRESS_EVERY_S)
        else:
            summary = runner.run(job_id, progress=report, progress_every_s=PROGRESS_EVERY_S)
        wall_s = time.monotonic() - wall_started
        paused = summary.paused
        reason = summary.pause_reason
        protected = (
            _protected_files(runner, cfg, sector)
            if cfg.data.max_cache_gb is not None and summary.pending + summary.running == 0
            else None
        )
    if paused:
        hint = _resume_hint(sector, run_dir.run_id)
        notify(
            cfg,
            "job_paused",
            f"SOLO paused the Sector {sector} run",
            f"{reason or 'A required resource is unavailable.'} Resume with: {hint}",
            level="action_needed",
            run_id=run_dir.run_id,
            job_id=job_id,
            resume_hint=hint,
        )
        log.warning("sector.paused", run_id=run_dir.run_id, reason=reason)
    counts = collect_sector(run_dir, cfg, job_id)
    done_now = max(0, summary.done + summary.failed - before.done - before.failed)
    per_min = round(done_now * 60.0 / wall_s, 2) if wall_s > 0 else None
    calls = list(_read_json(run_dir.sector_path).get("calls") or [])
    calls.append(
        {
            "started_at": started_at.isoformat(timespec="seconds"),
            "resume": resume,
            "workers": n_workers,
            "wall_s": round(wall_s, 1),
            "n_processed": done_now,
            "items_per_min": per_min,
            "paused": paused,
        }
    )
    fields: dict[str, Any] = {"calls": calls, "paused": paused, "pause_reason": reason}
    if done_now:
        fields.update(workers=n_workers, wall_s=round(wall_s, 1), items_per_min=per_min)
    _update_sector_json(run_dir, fields)
    _finish_provenance(run_dir, started_at, summary)
    if protected is not None:
        evict_files(cfg, protect=protected)
    close_download_sessions()
    log.info(
        "sector.run_done",
        run_id=run_dir.run_id,
        n_done=counts["n_done"],
        n_failed=counts["n_failed"],
        n_pending=counts["n_pending"],
        wall_s=round(wall_s, 1),
    )
    if not paused and not counts["n_pending"]:
        notify(
            cfg,
            "sector_finished",
            f"Sector {sector} search finished",
            f"{counts['n_done']:,} stars searched in {english_duration(wall_s / 60.0)}; "
            f"{counts['n_failed']:,} had problems; {counts['n_above']:,} events above threshold. "
            f"Next step: uv run solo vet --run-id {run_dir.run_id}",
            sector=sector,
            run_id=run_dir.run_id,
        )
    return run_dir
