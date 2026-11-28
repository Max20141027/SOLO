from __future__ import annotations

import contextlib
import json
import math
import os
import sqlite3
import time
import zlib
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yaml

from solo import findings
from solo.asteroids import precompute_asteroids
from solo.config import SoloConfig
from solo.data.asteroids_local import CONES_NAME, LocalAsteroidClient
from solo.data.bulk import LIGHTCURVE_BYTES, BulkDownloadError
from solo.data.cache import Manifest
from solo.data.clients import GaiaClient, SimbadClient, SkybotClient
from solo.data.guard import LEDGER_ENV
from solo.data.tables import (
    SOURCE_NAMES,
    KnownSources,
    TableError,
    empty_table,
    known_sources,
)
from solo.data.tpf import TPF_BYTES, fetch_tpf, read_tpf, tpf_file_index
from solo.io.atomic import atomic_write_text, replace_with_retry, unique_tmp_path
from solo.io.records import read_events, write_events
from solo.io.rundir import RunDir
from solo.io.vetting import read_vetting, write_flags, write_verdicts, write_vetting
from solo.jobs import ItemOutcome, JobBusyError, JobItem, JobRunner, JobSummary
from solo.logging import get_logger
from solo.models import (
    DetrendRecord,
    EventRecord,
    LightCurveRecord,
    PipelineFlags,
    TargetRecord,
    Verdict,
    VettingResult,
)
from solo.sector import english_duration
from solo.stages.s4_vetting.background import (
    TEST_BKG_EXCURSION,
    TEST_SAP_CONCORDANCE,
    background_rows,
)
from solo.stages.s4_vetting.background import TEST_VERSION as BACKGROUND_VERSION
from solo.stages.s4_vetting.binaries import (
    apply_stellar_companions,
    load_exclusions,
    stellar_companions,
)
from solo.stages.s4_vetting.cascade import (
    LEAD_SNR_MARGIN,
    SUPPLEMENTARY_TIERS,
    TEST_SPECS,
    TestSpec,
    decide,
    lead_clean,
)
from solo.stages.s4_vetting.codip import codip_rows
from solo.stages.s4_vetting.context import VetContext, detrend_for_event
from solo.stages.s4_vetting.crowding import apply_crowding, time_crowding
from solo.stages.s4_vetting.ensemble import (
    ENSEMBLE_NAME,
    Ensemble,
    build_ensemble,
    read_ensemble,
    star_files_from_run,
    time_range_from_stars,
    write_ensemble,
)
from solo.stages.s4_vetting.leakage import apply_neighbour_leaks, neighbour_leaks
from solo.stages.s4_vetting.pointing import TEST_DUMP_JITTER, pointing_rows
from solo.stages.s4_vetting.pointing import TEST_VERSION as POINTING_VERSION
from solo.stages.s4_vetting.recovery import recovery_rows
from solo.stages.s4_vetting.tier0 import sector_coincidence
from solo.stages.s4_vetting.tier0 import shape as shape_test
from solo.stages.s4_vetting.tier1 import PM_MARGIN_ARCSEC, Tier1Services, run_tier1
from solo.stages.s4_vetting.tier2 import centroid as centroid_test
from solo.stages.s4_vetting.tier2 import pixel_blur as pixel_blur_test
from solo.stages.s4_vetting.tier3 import OtherSector, multi_sector
from solo.stages.s4_vetting.variability import TEST_NAME as VARIABILITY_TEST
from solo.stages.s4_vetting.variability import TEST_VERSION as VARIABILITY_VERSION
from solo.stages.s4_vetting.variability import variability
from solo.stages.s4_vetting.wave import TEST_NAME as WAVE_TEST
from solo.stages.s4_vetting.wave import TEST_VERSION as WAVE_VERSION
from solo.stages.s4_vetting.wave import periodic_wave

log = get_logger(__name__)

__all__ = [
    "CAP_NOTE",
    "KNOWN_DIR_NAME",
    "STAGE_L2",
    "STAGE_T1",
    "STAGE_T2",
    "STAGE_T3",
    "STAGE_VAR",
    "VET_CONFIG_NAME",
    "VET_RULES_TAG",
    "VET_RULES_VERSION",
    "VET_STATE_NAME",
    "VetProgressExists",
    "VetRulesChanged",
    "VetServices",
    "build_services",
    "load_known_sources",
    "run_search_config",
    "vet_run",
    "vet_star_deep",
    "vet_star_multisector",
    "vet_star_tier1",
    "vet_star_tpf",
    "vet_star_variability",
]

STAGE_VAR = "vet_var"
STAGE_T1 = "vet_t1"
STAGE_L2 = "vet_l2"
STAGE_T2 = "vet_t2"
STAGE_T3 = "vet_t3"
STAGE_ORDER = (STAGE_VAR, STAGE_T1, STAGE_L2, STAGE_T2, STAGE_T3)
STAGE_TIER = {STAGE_VAR: 0, STAGE_T1: 1, STAGE_L2: 2, STAGE_T2: 2, STAGE_T3: 3}
CPU_STAGES = frozenset({STAGE_VAR, STAGE_L2})
STAGE_TITLES = {
    STAGE_VAR: (
        "checking how steady each star is, and whether the dip is in the raw light and "
        "not in the sky background (uses the processor)"
    ),
    STAGE_T1: "checking neighbouring stars, asteroids and catalogues (needs the internet)",
    STAGE_L2: "fitting transit models to the strongest events (heavy on the processor)",
    STAGE_T2: "checking the pixel images for contamination (downloads pixel files)",
    STAGE_T3: "looking for the same event in other sectors (downloads other sectors)",
}
ANNOUNCE_EVERY_S = 60.0
LEAD_POPUP_EVERY_S = 120.0
HEARTBEAT_EVERY_S = 600.0
FINDINGS_EVERY_LINES = 5
MIN_ITEMS_FOR_ETA = 10
WORKER_PATHS = {
    STAGE_VAR: "solo.vet:vet_star_variability",
    STAGE_T1: "solo.vet:vet_star_tier1",
    STAGE_L2: "solo.vet:vet_star_deep",
    STAGE_T2: "solo.vet:vet_star_tpf",
    STAGE_T3: "solo.vet:vet_star_multisector",
}
ITEM_TIMEOUT_S = {
    STAGE_VAR: 600.0,
    STAGE_T1: 600.0,
    STAGE_L2: 900.0,
    STAGE_T2: 600.0,
    STAGE_T3: 900.0,
}
STAGE_CAP_FIELD = {
    STAGE_VAR: "max_tier1_events",
    STAGE_T1: "max_tier1_events",
    STAGE_L2: "max_level2_events",
    STAGE_T2: "max_tier2_events",
    STAGE_T3: "max_tier3_events",
}
CAP_NOTE = "cap"
KNOWN_NOTE = "already a known object; not vetted further"
HEAVY_STAGES = frozenset({STAGE_L2, STAGE_T2, STAGE_T3})
CASCADE_NOTE = "cascade stopped"
VET_CONFIG_NAME = "vet_config.yaml"
VET_STATE_NAME = "vet_run.json"
LEADS_STATE_NAME = "vet_leads.json"
KNOWN_DIR_NAME = "vet_known"
KNOWN_PROVENANCE_NAME = "provenance.json"
MAX_TIER = 3
ENV_OVERRIDES = ("SOLO_DATA_DIR", "SOLO_DRIVE_LABEL")
SEARCH_SECTIONS = ("ingest", "detrend", "search", "shapes")
SERVICE_NOTES = {
    "gaia": "Gaia query failed",
    "simbad": "SIMBAD unavailable",
    "skybot": "SkyBoT unavailable",
}
EPOCH_NOTE = "epoch outside"
OUTAGE_MIN_STARS = 3
OUTAGE_FRACTION = 0.25
MAX_OTHER_SECTORS = 20
TYPICAL_OTHER_SECTORS = 4
PLAN_MIN_BYTES = 100_000_000
GB = 1.0e9
HOURS_PER_DAY = 24.0
LOW_TOLERANCE_D = 0.05
STAR_FIELDS = (
    "tmag",
    "camera",
    "ccd",
    "ra_deg",
    "dec_deg",
    "teff_k",
    "radius_rsun",
    "crowdsap",
    "t_start",
    "t_end",
)
DRIVE_ERROR_NAMES = frozenset({"DriveNotConnected", "DataRootUnavailable"})
BLOCKED_ERROR_NAME = "DownloadBlocked"
DRIVE_NOTE_PREFIXES = ("DriveNotConnected", "DataRootUnavailable")
PAUSE_DRIVE = "drive"
PAUSE_BLOCKED = "download_blocked"
PAUSE_SERVICE = "service"
VET_RULES_VERSION = 6
VET_RULES_TAG = f"rules-{VET_RULES_VERSION}"
VARIABILITY_SPEC = TestSpec(VARIABILITY_TEST, 0, True)
BACKGROUND_SPECS = (
    TestSpec(TEST_BKG_EXCURSION, 0, True),
    TestSpec(TEST_SAP_CONCORDANCE, 0, True),
)
POINTING_SPEC = TestSpec(TEST_DUMP_JITTER, 0, True)
WAVE_SPEC = TestSpec(WAVE_TEST, 0, True)
STAGE_VAR_SPECS = (VARIABILITY_SPEC, *BACKGROUND_SPECS, POINTING_SPEC, WAVE_SPEC)
STAGE_VAR_TESTS = frozenset(spec.name for spec in STAGE_VAR_SPECS)
NOT_RUN_VERSIONS = {
    VARIABILITY_TEST: VARIABILITY_VERSION,
    TEST_BKG_EXCURSION: BACKGROUND_VERSION,
    TEST_SAP_CONCORDANCE: BACKGROUND_VERSION,
    TEST_DUMP_JITTER: POINTING_VERSION,
    WAVE_TEST: WAVE_VERSION,
}
PENDING_RESET = (
    "state = 'pending', attempts = 0, error = '', result_json = '{}',"
    " started_at = NULL, finished_at = NULL, duration_s = NULL"
)


@dataclass
class VetServices:
    known: KnownSources
    gaia: GaiaClient | None = None
    simbad: SimbadClient | None = None
    skybot: SkybotClient | LocalAsteroidClient | None = None


@dataclass(frozen=True)
class _Context:
    cfg: SoloConfig
    search_cfg: SoloConfig
    run_root: Path
    run_id: str
    known_dir: Path

    @property
    def resume_hint(self) -> str:
        return vet_resume_hint(self.run_id, root=self.cfg.data.root)


def vet_resume_hint(run_id: str, flags: str = "", root: Path | str | None = None) -> str:
    parts = [f"uv run solo vet --run-id {run_id}"]
    if flags:
        parts.append(flags)
    if root is not None:
        parts.append(f'--data-dir "{root}"')
    parts.append("--resume")
    return " ".join(parts)


_CONFIG_CACHE: dict[tuple[str, int, int], SoloConfig] = {}
_KNOWN_CACHE: dict[tuple[str, int], KnownSources] = {}
_SERVICE_CACHE: dict[tuple[str, int], VetServices] = {}
_TPF_INDEX_CACHE: dict[tuple[str, int], pd.DataFrame] = {}
_INJECTED: dict[str, VetServices] = {}


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _finite_dict(values: Mapping[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in values.items():
        number = _number(value)
        if number is not None:
            out[str(key)] = number
    return out


def _event_dump(event: EventRecord) -> dict[str, Any]:
    dumped = event.model_dump(mode="json")
    dumped["level1_shape"] = _finite_dict(event.level1_shape)
    dumped["level2_evidence"] = _finite_dict(event.level2_evidence)
    return dumped


def _rows_dump(rows: Sequence[VettingResult]) -> list[dict[str, Any]]:
    return [row.model_dump(mode="json") for row in rows]


def _event_seed(seed: int, event_id: str) -> int:
    sequence = np.random.SeedSequence([int(seed), zlib.crc32(event_id.encode("utf-8"))])
    return int(sequence.generate_state(1)[0])


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _exception_names(exc: BaseException) -> set[str]:
    return {cls.__name__ for cls in type(exc).__mro__}


def _is_drive_error(exc: BaseException) -> bool:
    return bool(_exception_names(exc) & DRIVE_ERROR_NAMES)


def _blocked_reason(exc: BaseException) -> str | None:
    if BLOCKED_ERROR_NAME not in _exception_names(exc):
        return None
    reason = getattr(exc, "reason", None)
    return str(reason) if reason else "blocked"


def _is_service_error(exc: BaseException) -> bool:
    if isinstance(exc, requests.RequestException | OSError | BulkDownloadError):
        return True
    return (
        "MastDownloadError" in _exception_names(exc)
        and getattr(exc, "last_error", None) is not None
    )


def _drive_check(
    cfg: SoloConfig, action: str, resume_hint: str = "", *, quiet: bool = True
) -> None:
    from solo.data.guard import require_drive

    require_drive(cfg, action=action, resume_hint=resume_hint, quiet=quiet)


def _notify(
    cfg: SoloConfig, kind: str, title: str, message: str, *, level: str = "info", **payload: Any
) -> None:
    try:
        from solo.notify import notify

        notify(cfg, kind, title, message, level=level, **payload)
    except Exception as exc:
        log.warning("vet.notify_failed", kind=kind, error=str(exc))


def _load_config(path: str | Path) -> SoloConfig:
    resolved = Path(path)
    stat = resolved.stat()
    key = (str(resolved), stat.st_mtime_ns, stat.st_size)
    cached = _CONFIG_CACHE.get(key)
    if cached is not None:
        return cached
    raw = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    saved = {name: os.environ.pop(name) for name in ENV_OVERRIDES if name in os.environ}
    try:
        cfg = SoloConfig.model_validate(raw)
    finally:
        os.environ.update(saved)
    _CONFIG_CACHE[key] = cfg
    return cfg


def run_search_config(run_dir: RunDir, cfg: SoloConfig) -> SoloConfig:
    path = run_dir.config_path
    if not path.is_file():
        return cfg
    try:
        stored = _load_config(path)
    except Exception as exc:
        log.warning("vet.run_config_unreadable", path=str(path), error=str(exc))
        return cfg
    return stored.model_copy(update={"data": cfg.data})


def _context(params: Mapping[str, Any]) -> _Context:
    cfg = _load_config(str(params["config_path"]))
    search_path = params.get("search_config_path")
    search = _load_config(str(search_path)) if search_path else cfg
    search = search.model_copy(update={"data": cfg.data})
    return _Context(
        cfg=cfg,
        search_cfg=search,
        run_root=Path(str(params["run_root"])),
        run_id=str(params["run_id"]),
        known_dir=Path(str(params["known_dir"])),
    )


def _read_known_dir(directory: Path, sector: int | None) -> KnownSources:
    frames: dict[str, Any] = {}
    for name in SOURCE_NAMES:
        path = directory / f"{name}.parquet"
        frames[name] = pd.read_parquet(path) if path.is_file() else empty_table(name)
    return KnownSources(sector=sector, **frames)


def build_services(
    cfg: SoloConfig, known: KnownSources, run_root: Path | None = None
) -> VetServices:
    asteroids: SkybotClient | LocalAsteroidClient
    if cfg.vetting.asteroid.provider == "local":
        if run_root is None:
            raise ValueError("the local asteroid check needs the run folder")
        asteroids = LocalAsteroidClient.from_run(run_root)
    else:
        asteroids = SkybotClient(cfg)
    simbad = None if os.environ.get("SOLO_SKIP_SIMBAD") == "1" else SimbadClient(cfg)
    return VetServices(known=known, gaia=GaiaClient(cfg), simbad=simbad, skybot=asteroids)


def _services(ctx: _Context) -> VetServices:
    injected = _INJECTED.get(str(ctx.run_root))
    if injected is not None:
        return injected
    key = (str(ctx.run_root), id(ctx.cfg))
    cached = _SERVICE_CACHE.get(key)
    if cached is not None:
        return cached
    marker = ctx.known_dir / KNOWN_PROVENANCE_NAME
    stamp = marker.stat().st_mtime_ns if marker.is_file() else 0
    known_key = (str(ctx.known_dir), stamp)
    known = _KNOWN_CACHE.get(known_key)
    if known is None:
        known = _read_known_dir(ctx.known_dir, None)
        _KNOWN_CACHE[known_key] = known
    services = build_services(ctx.cfg, known, ctx.run_root)
    _SERVICE_CACHE[key] = services
    return services


def _stub_target(tic_id: int, star: Mapping[str, Any]) -> TargetRecord:
    crowdsap = _number(star.get("crowdsap"))
    contratio = max(0.0, 1.0 / crowdsap - 1.0) if crowdsap is not None and crowdsap > 0 else None
    return TargetRecord(
        tic_id=int(tic_id),
        ra_deg=_number(star.get("ra_deg")),
        dec_deg=_number(star.get("dec_deg")),
        tmag=_number(star.get("tmag")),
        teff_k=_number(star.get("teff_k")),
        radius_rsun=_number(star.get("radius_rsun")),
        contratio=contratio,
        stellar_source="SPOC header (sector stars table)",
    )


def _stub_lc(tic_id: int, sector: int, star: Mapping[str, Any]) -> LightCurveRecord:
    start, end = _number(star.get("t_start")), _number(star.get("t_end"))
    time_axis = (
        np.array([start, end])
        if start is not None and end is not None and end > start
        else np.empty(0)
    )
    n = time_axis.size
    return LightCurveRecord(
        tic_id=int(tic_id),
        sector=int(sector),
        author="SPOC",
        cadence_s=120.0,
        flux_column="pdcsap_flux",
        time=time_axis,
        flux=np.ones(n),
        flux_err=np.ones(n),
        quality=np.zeros(n, dtype=np.int32),
        usable=np.ones(n, dtype=bool),
        meta={"stub": 1},
    )


def _stub_det(tic_id: int, sector: int, lc: LightCurveRecord) -> DetrendRecord:
    n = lc.time.size
    return DetrendRecord(
        tic_id=int(tic_id),
        sector=int(sector),
        method="stub",
        trend=np.ones(n),
        flux_flat=np.ones(n),
        usable=np.ones(n, dtype=bool),
        transit_mask=np.zeros(n, dtype=bool),
        point_scatter_ppm=0.0,
    )


def _events_from_payload(payload: Mapping[str, Any]) -> tuple[list[EventRecord], list[EventRecord]]:
    every = [EventRecord.model_validate(raw) for raw in payload["events"]]
    wanted_ids = set(payload["event_ids"])
    return every, [event for event in every if event.event_id in wanted_ids]


def _not_run_row(event: EventRecord, spec: TestSpec, note: str) -> VettingResult:
    return VettingResult(
        event_id=event.event_id,
        tic_id=event.tic_id,
        sector=event.sector,
        tier=spec.tier,
        test=spec.name,
        status="not_run",
        note=note,
        test_version=NOT_RUN_VERSIONS.get(spec.name, "1"),
    )


def _specs_of_tier(tier: int) -> list[TestSpec]:
    return [spec for spec in TEST_SPECS if spec.tier == tier]


def _star_file(item: JobItem, cfg: SoloConfig) -> Path:
    given = item.payload.get("file")
    if isinstance(given, str) and given and Path(given).is_file():
        return Path(given)
    from solo.sector import ensure_star_file

    return Path(
        ensure_star_file(item.tic_id, item.sector, cfg, file_name=item.payload.get("file_name"))
    )


def _rebuild_star(item: JobItem, ctx: _Context, *, level1: bool = False) -> Any:
    from solo.sector import analyze_star

    path = _star_file(item, ctx.cfg)
    return analyze_star(path, ctx.search_cfg, run_id=ctx.run_id, level1=level1)


def _check_rebuild(events: Sequence[EventRecord], products: Any) -> None:
    rebuilt = list(products.events)
    for event in events:
        tolerance = max(0.5 * event.duration_h / HOURS_PER_DAY, LOW_TOLERANCE_D)
        if not any(abs(other.t0 - event.t0) <= tolerance for other in rebuilt):
            raise RuntimeError(
                f"the rebuilt light curve of TIC {event.tic_id} sector {event.sector} does not "
                f"reproduce event {event.event_id}; the data file or the search settings changed "
                "since the sector run"
            )


def _vet_context(
    event: EventRecord, products: Any, cfg: SoloConfig, star_events: list[EventRecord]
) -> VetContext:
    detrends = list(products.detrends)
    return VetContext(
        event=event,
        lc=products.lc,
        det=detrend_for_event(event, detrends),
        target=products.target,
        cfg=cfg,
        star_events=star_events,
        detrends=detrends,
    )


def _service_failures(rows: Sequence[VettingResult]) -> list[str]:
    found: set[str] = set()
    for row in rows:
        if row.status != "not_run":
            continue
        for name, prefix in SERVICE_NOTES.items():
            if row.note.startswith(prefix) and EPOCH_NOTE not in row.note:
                found.add(name)
    return sorted(found)


def _drive_lost(ctx: _Context, rows: Sequence[VettingResult]) -> None:
    for row in rows:
        if row.status == "not_run" and row.note.startswith(DRIVE_NOTE_PREFIXES):
            _drive_check(ctx.cfg, "tier-1 vetting", ctx.resume_hint)
            return


def vet_star_tier1(item: JobItem, params: dict[str, Any]) -> ItemOutcome:
    ctx = _context(params)
    _drive_check(ctx.cfg, "tier-1 vetting", ctx.resume_hint)
    every, wanted = _events_from_payload(item.payload)
    star = item.payload.get("star", {})
    target = _stub_target(item.tic_id, star)
    lc = _stub_lc(item.tic_id, item.sector, star)
    det = _stub_det(item.tic_id, item.sector, lc)
    services = _services(ctx)
    tier1 = Tier1Services(
        known=services.known, gaia=services.gaia, simbad=services.simbad, skybot=services.skybot
    )
    rows: list[VettingResult] = []
    for event in wanted:
        vet_ctx = VetContext(
            event=event,
            lc=lc,
            det=det,
            target=target,
            cfg=ctx.cfg,
            star_events=every,
            detrends=[det],
        )
        rows.extend(run_tier1(vet_ctx, tier1))
    _drive_lost(ctx, rows)
    return ItemOutcome(
        status="done",
        result={"results": _rows_dump(rows), "inconclusive": _service_failures(rows)},
    )


def _attach_deep(events: list[EventRecord], products: Any, cfg: SoloConfig) -> list[EventRecord]:
    from solo.stages.s3_search.evidence import attach_level2
    from solo.stages.s3_search.periodic import attach_periodic

    deep = attach_level2(
        events, products.lc, products.detrends, products.target, cfg, seed=cfg.compute.seed
    )
    return attach_periodic(deep, products.lc, products.detrends, products.target, cfg, n_threads=1)


def _variability_rows(
    wanted: Sequence[EventRecord], every: list[EventRecord], products: Any, cfg: SoloConfig
) -> list[VettingResult]:
    rows: list[VettingResult] = []
    for event in wanted:
        try:
            rows.append(variability(_vet_context(event, products, cfg, every)))
        except Exception as exc:
            log.warning("vet.variability_failed", event_id=event.event_id, error=repr(exc))
            note = f"the variability check failed: {exc!r}"
            rows.append(_not_run_row(event, VARIABILITY_SPEC, note))
        try:
            rows.append(periodic_wave(_vet_context(event, products, cfg, every)))
        except Exception as exc:
            log.warning("vet.wave_failed", event_id=event.event_id, error=repr(exc))
            note = f"the periodic-wave check failed: {exc!r}"
            rows.append(_not_run_row(event, WAVE_SPEC, note))
    return rows


def _background_rows(
    wanted: Sequence[EventRecord], item: JobItem, cfg: SoloConfig
) -> list[VettingResult]:
    try:
        path = _star_file(item, cfg)
        rows = background_rows(wanted, path, cfg.vetting.sap_concordance)
        if any(row.status == "not_run" for row in rows) and not Path(path).is_file():
            _drive_check(cfg, "variability vetting")
        return rows
    except Exception as exc:
        if _is_drive_error(exc):
            raise
        log.warning("vet.background_failed", tic_id=item.tic_id, error=repr(exc))
        note = f"the sky-background check failed: {type(exc).__name__}: {exc}"
        return [_not_run_row(event, spec, note) for event in wanted for spec in BACKGROUND_SPECS]


def _pointing_rows(
    wanted: Sequence[EventRecord], item: JobItem, cfg: SoloConfig
) -> list[VettingResult]:
    try:
        return pointing_rows(wanted, _star_file(item, cfg), cfg)
    except Exception as exc:
        if _is_drive_error(exc):
            raise
        log.warning("vet.pointing_failed", tic_id=item.tic_id, error=repr(exc))
        note = f"the dump-jitter check failed: {type(exc).__name__}: {exc}"
        return [_not_run_row(event, POINTING_SPEC, note) for event in wanted]


def vet_star_variability(item: JobItem, params: dict[str, Any]) -> ItemOutcome:
    ctx = _context(params)
    _drive_check(ctx.cfg, "variability vetting", ctx.resume_hint)
    every, wanted = _events_from_payload(item.payload)
    products = _rebuild_star(item, ctx)
    _check_rebuild(wanted, products)
    rows = _variability_rows(wanted, every, products, ctx.cfg)
    rows.extend(_background_rows(wanted, item, ctx.cfg))
    rows.extend(_pointing_rows(wanted, item, ctx.cfg))
    return ItemOutcome(status="done", result={"results": _rows_dump(rows)})


def vet_star_deep(item: JobItem, params: dict[str, Any]) -> ItemOutcome:
    ctx = _context(params)
    _drive_check(ctx.cfg, "Level-2 vetting", ctx.resume_hint)
    every, wanted = _events_from_payload(item.payload)
    products = _rebuild_star(item, ctx)
    _check_rebuild(wanted, products)
    deep = _attach_deep(wanted, products, ctx.cfg) if wanted else []
    rows: list[VettingResult] = []
    for event in deep:
        try:
            rows.append(shape_test(_vet_context(event, products, ctx.cfg, every)))
        except Exception as exc:
            log.warning("vet.shape_rerun_failed", event_id=event.event_id, error=repr(exc))
    return ItemOutcome(
        status="done",
        result={"events": [_event_dump(event) for event in deep], "results": _rows_dump(rows)},
    )


def _tpf_index(cfg: SoloConfig, sector: int) -> pd.DataFrame:
    key = (str(cfg.data.root), int(sector))
    cached = _TPF_INDEX_CACHE.get(key)
    if cached is None:
        cached = tpf_file_index(sector, cfg)
        _TPF_INDEX_CACHE[key] = cached
    return cached


def _obtain_tpf(tic_id: int, sector: int, cfg: SoloConfig) -> tuple[Any, int]:
    with Manifest(cfg.data.root) as manifest:
        cached = (
            manifest.lookup(
                tic_id=tic_id, sector=sector, author="SPOC", cadence_s=120.0, product="tp"
            )
            is not None
        )
        index = None if cached else _tpf_index(cfg, sector)
        path = Path(fetch_tpf(tic_id, sector, cfg, manifest, index=index))
    return read_tpf(path), 0 if cached else path.stat().st_size


def _gaia_sources(ctx: _Context, target: TargetRecord) -> pd.DataFrame | None:
    ra, dec = target.ra_deg, target.dec_deg
    if ra is None or dec is None:
        return None
    gaia = _services(ctx).gaia
    if gaia is None:
        return None
    settings = ctx.cfg.vetting.neighbours
    radius = settings.radius_px * settings.pixel_arcsec + PM_MARGIN_ARCSEC
    try:
        return gaia.cone(ra, dec, radius)
    except Exception as exc:
        if _is_drive_error(exc):
            raise
        log.warning("vet.gaia_sources_unavailable", tic_id=target.tic_id, error=repr(exc))
        return None


def _blocked_outcome(exc: BaseException, reason: str) -> ItemOutcome:
    return ItemOutcome(
        status="done", result={"results": [], "blocked": reason, "message": str(exc)[:500]}
    )


def _pixel_rows(
    vet_ctx: VetContext,
    specs: Sequence[TestSpec],
    tpf: Any,
    sources: pd.DataFrame | None,
    seed: int,
) -> list[VettingResult]:
    rows: list[VettingResult] = []
    for spec in specs:
        try:
            if spec.name == centroid_spec_name():
                rows.append(centroid_test(vet_ctx, tpf, sources, seed=seed))
            else:
                rows.append(pixel_blur_test(vet_ctx, tpf, seed=seed))
        except Exception as exc:
            if _is_drive_error(exc):
                raise
            log.warning(
                "vet.pixel_test_failed",
                event_id=vet_ctx.event.event_id,
                test=spec.name,
                error=repr(exc),
            )
            rows.append(_not_run_row(vet_ctx.event, spec, f"{type(exc).__name__}: {exc}"))
    return rows


def centroid_spec_name() -> str:
    return _specs_of_tier(2)[0].name


def vet_star_tpf(item: JobItem, params: dict[str, Any]) -> ItemOutcome:
    ctx = _context(params)
    _drive_check(ctx.cfg, "tier-2 vetting", ctx.resume_hint)
    every, wanted = _events_from_payload(item.payload)
    specs = _specs_of_tier(2)
    try:
        tpf, downloaded = _obtain_tpf(item.tic_id, item.sector, ctx.cfg)
    except Exception as exc:
        if _is_drive_error(exc):
            raise
        reason = _blocked_reason(exc)
        if reason is not None:
            return _blocked_outcome(exc, reason)
        note = f"TPF unavailable: {type(exc).__name__}: {exc}"
        log.warning("vet.tpf_unavailable", tic_id=item.tic_id, sector=item.sector, error=note)
        rows = [_not_run_row(event, spec, note) for event in wanted for spec in specs]
        result: dict[str, Any] = {"results": _rows_dump(rows), "bytes": 0}
        if _is_service_error(exc):
            result["inconclusive"] = ["archive"]
        return ItemOutcome(status="done", result=result)
    products = _rebuild_star(item, ctx)
    _check_rebuild(wanted, products)
    sources = _gaia_sources(ctx, products.target)
    rows = []
    for event in wanted:
        vet_ctx = _vet_context(event, products, ctx.cfg, every)
        seed = _event_seed(ctx.cfg.compute.seed, event.event_id)
        rows.extend(_pixel_rows(vet_ctx, specs, tpf, sources, seed))
    return ItemOutcome(
        status="done", result={"results": _rows_dump(rows), "bytes": int(downloaded)}
    )


@dataclass
class _OtherSectors:
    others: list[OtherSector] = field(default_factory=list)
    listed: int = 0
    downloaded: int = 0
    blocked: str | None = None
    failures: list[str] = field(default_factory=list)
    service_down: bool = False


def _cached_light_curve(manifest: Manifest, item: JobItem, sector: int, cfg: SoloConfig) -> bool:
    return any(
        manifest.lookup(
            tic_id=item.tic_id,
            sector=sector,
            author=author,
            cadence_s=float(cfg.data.cadence_s),
            product="lc",
        )
        is not None
        for author in cfg.data.author_priority
    )


def _other_sectors(item: JobItem, ctx: _Context) -> _OtherSectors:
    from solo.data.mast import fetch_lightcurve
    from solo.pipeline import available_sectors
    from solo.sector import analyze_star

    cfg = ctx.cfg
    listed = [s for s in available_sectors(item.tic_id, cfg) if s != item.sector]
    found = _OtherSectors(listed=len(listed))
    with Manifest(cfg.data.root) as manifest:
        for sector in listed[:MAX_OTHER_SECTORS]:
            was_cached = _cached_light_curve(manifest, item, sector, cfg)
            try:
                path, _entry = fetch_lightcurve(item.tic_id, sector, cfg, manifest)
                if not was_cached:
                    found.downloaded += Path(path).stat().st_size
                products = analyze_star(Path(path), ctx.search_cfg, run_id=ctx.run_id, level1=False)
            except Exception as exc:
                if _is_drive_error(exc):
                    raise
                reason = _blocked_reason(exc)
                if reason is not None:
                    found.blocked = reason
                    return found
                log.warning(
                    "vet.other_sector_unavailable",
                    tic_id=item.tic_id,
                    sector=sector,
                    error=repr(exc),
                )
                found.failures.append(f"sector {sector}: {type(exc).__name__}")
                found.service_down = found.service_down or _is_service_error(exc)
                continue
            found.others.append(
                OtherSector(sector=sector, lc=products.lc, events=list(products.events))
            )
    return found


def _annotate_missing(row: VettingResult, found: _OtherSectors) -> VettingResult:
    if not found.failures:
        return row
    metrics = dict(row.metrics)
    metrics["n_other_sectors_failed"] = len(found.failures)
    note = f"{row.note}; could not load {', '.join(found.failures[:5])}"
    return row.model_copy(update={"metrics": metrics, "note": note})


def vet_star_multisector(item: JobItem, params: dict[str, Any]) -> ItemOutcome:
    ctx = _context(params)
    _drive_check(ctx.cfg, "tier-3 vetting", ctx.resume_hint)
    every, wanted = _events_from_payload(item.payload)
    spec = _specs_of_tier(3)[0]
    try:
        found = _other_sectors(item, ctx)
    except Exception as exc:
        if _is_drive_error(exc):
            raise
        note = f"sector listing failed: {type(exc).__name__}: {exc}"
        log.warning("vet.sector_listing_failed", tic_id=item.tic_id, error=note)
        rows = [_not_run_row(event, spec, note) for event in wanted]
        result: dict[str, Any] = {"results": _rows_dump(rows), "bytes": 0}
        if _is_service_error(exc):
            result["inconclusive"] = ["mast"]
        return ItemOutcome(status="done", result=result)
    if found.blocked is not None:
        return ItemOutcome(
            status="done",
            result={"results": [], "blocked": found.blocked, "message": "download blocked"},
        )
    if found.listed and not found.others and found.failures:
        note = f"other-sector light curves unavailable: {', '.join(found.failures[:5])}"
        rows = [_not_run_row(event, spec, note) for event in wanted]
        result = {"results": _rows_dump(rows), "bytes": int(found.downloaded)}
        if found.service_down:
            result["inconclusive"] = ["mast"]
        return ItemOutcome(status="done", result=result)
    products = _rebuild_star(item, ctx)
    _check_rebuild(wanted, products)
    rows = []
    for event in wanted:
        try:
            row = multi_sector(_vet_context(event, products, ctx.cfg, every), found.others)
            rows.append(_annotate_missing(row, found))
        except Exception as exc:
            if _is_drive_error(exc):
                raise
            log.warning("vet.multi_sector_failed", event_id=event.event_id, error=repr(exc))
            rows.append(_not_run_row(event, spec, f"{type(exc).__name__}: {exc}"))
    return ItemOutcome(
        status="done",
        result={
            "results": _rows_dump(rows),
            "n_other_sectors": len(found.others),
            "bytes": int(found.downloaded),
        },
    )


def load_known_sources(cfg: SoloConfig, sector: int) -> tuple[KnownSources, list[str]]:
    frames: dict[str, Any] = {}
    snapshots: dict[str, Any] = {}
    missing: list[str] = []
    for name in SOURCE_NAMES:
        try:
            part = known_sources(cfg, sector, include=(name,))
        except TableError as exc:
            log.warning("vet.table_unavailable", table=name, error=str(exc))
            missing.append(name)
            continue
        frames[name] = getattr(part, name)
        snapshots.update(part.snapshots)
    return KnownSources(sector=int(sector), snapshots=snapshots, **frames), missing


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    tmp = unique_tmp_path(path)
    try:
        frame.to_parquet(tmp, index=False)
        replace_with_retry(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _persist_known(directory: Path, known: KnownSources, missing: Sequence[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in SOURCE_NAMES:
        _write_parquet(getattr(known, name), directory / f"{name}.parquet")
    record = {
        "sector": known.sector,
        "tables": known.provenance(),
        "missing": list(missing),
        "rows": {name: len(getattr(known, name)) for name in SOURCE_NAMES},
    }
    atomic_write_text(directory / KNOWN_PROVENANCE_NAME, json.dumps(record, indent=1, default=str))


class VetProgressExists(RuntimeError):
    pass


class VetRulesChanged(VetProgressExists):
    pass


def _read_state(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _has_vet_progress(db_path: Path) -> bool:
    if not db_path.is_file():
        return False
    marks = ",".join("?" for _ in STAGE_ORDER)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        row = conn.execute(
            f"SELECT COUNT(*) FROM items WHERE job_id IN ({marks}) AND state = 'done'",
            tuple(STAGE_ORDER),
        ).fetchone()
    except sqlite3.OperationalError:
        return False
    finally:
        conn.close()
    return bool(row and row[0])


def _reset_jobs(db_path: Path, job_ids: Sequence[str]) -> None:
    if not db_path.is_file():
        return
    with JobRunner(db_path, workers=1) as runner:
        for job_id in job_ids:
            try:
                active = runner.is_active(job_id)
            except LookupError:
                continue
            if active:
                raise JobBusyError(f"job {job_id!r} is being run by another process")
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        with conn:
            for job_id in job_ids:
                for table in ("items", "job_runs", "jobs"):
                    with contextlib.suppress(sqlite3.OperationalError):
                        conn.execute(f"DELETE FROM {table} WHERE job_id = ?", (job_id,))
    finally:
        conn.close()


def _requeue_items(db_path: Path, job_id: str, keys: Sequence[tuple[int, int]]) -> None:
    if not keys:
        return
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        with conn:
            conn.executemany(
                f"UPDATE items SET {PENDING_RESET}"
                " WHERE job_id = ? AND tic_id = ? AND sector = ? AND state = 'done'",
                [(job_id, int(tic), int(sector)) for tic, sector in keys],
            )
            conn.execute("UPDATE jobs SET status = 'partial' WHERE job_id = ?", (job_id,))
    finally:
        conn.close()


def _is_inconclusive(result_json: str) -> bool:
    try:
        result = json.loads(result_json)
    except ValueError:
        return False
    return isinstance(result, dict) and bool(result.get("inconclusive"))


def _retry_unfinished(db_path: Path, job_id: str, keys: Collection[tuple[int, int]]) -> int:
    wanted = set(keys)
    if not wanted:
        return 0
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        with conn:
            rows = conn.execute(
                "SELECT tic_id, sector, state, result_json FROM items"
                " WHERE job_id = ? AND state IN ('failed', 'done')",
                (job_id,),
            ).fetchall()
            stale = [
                (job_id, int(tic), int(sector))
                for tic, sector, state, result_json in rows
                if (int(tic), int(sector)) in wanted
                and (state == "failed" or _is_inconclusive(result_json))
            ]
            conn.executemany(
                f"UPDATE items SET {PENDING_RESET}"
                " WHERE job_id = ? AND tic_id = ? AND sector = ? AND state IN ('failed', 'done')",
                stale,
            )
            if stale:
                conn.execute("UPDATE jobs SET status = 'partial' WHERE job_id = ?", (job_id,))
    finally:
        conn.close()
    return len(stale)


def _differing_sections(left: SoloConfig, right: SoloConfig) -> list[str]:
    a, b = left.to_dict(include_machine_paths=False), right.to_dict(include_machine_paths=False)
    return [name for name in SEARCH_SECTIONS if a.get(name) != b.get(name)]


def _error_tail(text: str) -> str:
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return lines[-1].strip()[:300] if lines else ""


@dataclass
class _Live:
    announced: dict[str, findings.Lead] = field(default_factory=dict)
    text: str = ""
    lines: int = 0
    printed: bool = False
    popup_at: dict[str, float] = field(default_factory=dict)
    heartbeat_at: float = 0.0
    parsed: dict[tuple[str, int, int], list[VettingResult]] = field(default_factory=dict)
    inverted: pd.DataFrame | None = None
    inverted_loaded: bool = False
    search_cfg: SoloConfig | None = None
    leads_note: str | None = None


class _Run:
    def __init__(
        self,
        run_dir: RunDir,
        cfg: SoloConfig,
        *,
        max_tier: int,
        vet_all: bool,
        workers: int | None,
        network_workers: int,
        services: VetServices | None,
        resume: bool,
        in_process: bool,
        progress_every_s: float,
        announce: Callable[[str], None] | None,
        command_hint: str | None = None,
        restart: bool = True,
    ) -> None:
        if not 0 <= max_tier <= MAX_TIER:
            raise ValueError(f"max_tier must be between 0 and {MAX_TIER}, got {max_tier}")
        if network_workers < 1:
            raise ValueError("network_workers must be at least 1")
        self.run_dir = run_dir
        self.cfg = cfg
        self.max_tier = max_tier
        self.vet_all = vet_all
        self.workers = workers if workers is not None else cfg.compute.resolved_workers()
        self.network_workers = network_workers
        self.services = services
        self.resume = resume
        self.in_process = in_process
        self.progress_every_s = progress_every_s
        self.announce = announce
        self.command_hint = command_hint
        self.restart = restart
        self.events: dict[str, EventRecord] = {}
        self.order: list[str] = []
        self.results: dict[str, dict[str, VettingResult]] = {}
        self.stars: dict[int, dict[str, Any]] = {}
        self.files: dict[tuple[int, int], str] = {}
        self.star_events: dict[tuple[int, int], list[EventRecord]] = {}
        self.star_names: dict[int, str] = {}
        self.known = KnownSources()
        self.missing_tables: list[str] = []
        self.flags: list[PipelineFlags] = []
        self.cap_dropped: dict[str, set[str]] = {}
        self.caps_info: dict[str, dict[str, int]] = {}
        self.stage_failures: dict[str, dict[int, str]] = {}
        self.stage_info: dict[str, dict[str, Any]] = {}
        self.completed_stages: list[str] = []
        self.reached_tier = -1
        self.paused = False
        self.pause_reason = ""
        self.pause_kind = ""
        self.n_missing_tier0 = 0
        self.differing: list[str] = []
        self.started_at = _utc_now()
        self.params: dict[str, Any] = {}
        self.not_run_counts: Counter[str] = Counter()
        self.live = _Live()

    def run(self) -> dict[str, Any]:
        self._guard_drive()
        previous_ledger = os.environ.get(LEDGER_ENV)
        self._prepare()
        try:
            self._stage0()
            self._persist()
            self._live_stage0()
            for stage in STAGE_ORDER:
                if self.paused:
                    break
                if STAGE_TIER[stage] > self.max_tier:
                    continue
                self._run_stage(stage)
                self._persist()
        finally:
            _INJECTED.pop(str(self.run_dir.root), None)
            if previous_ledger is None:
                os.environ.pop(LEDGER_ENV, None)
            else:
                os.environ[LEDGER_ENV] = previous_ledger
        counts = self._counts()
        log.info(
            "vet.done",
            run_id=self.run_dir.run_id,
            n_events=counts["n_events"],
            n_survivors=counts["n_survivors"],
            n_known=counts["n_known"],
            n_rejected=counts["n_rejected"],
            not_run=counts["not_run"],
            caps_hit={s: c["dropped"] for s, c in self.caps_info.items() if c["dropped"]},
            paused=self.paused,
        )
        return counts

    @property
    def resume_hint(self) -> str:
        return self.command_hint or vet_resume_hint(self.run_dir.run_id, root=self.cfg.data.root)

    def _guard_drive(self) -> None:
        _drive_check(
            self.cfg,
            f"vet run {self.run_dir.run_id}",
            self.resume_hint,
            quiet=False,
        )

    def _prepare(self) -> None:
        run_dir = self.run_dir
        if not run_dir.events_path.is_file():
            raise FileNotFoundError(
                f"{run_dir.events_path} not found; run the sector search for this run first"
            )
        if not run_dir.tier0_path.is_file():
            raise FileNotFoundError(
                f"{run_dir.tier0_path} not found; the sector run did not write the tier-0 results"
            )
        if self.resume:
            self._check_rules()
        if not self.resume:
            if not self.restart and _has_vet_progress(run_dir.jobs_path):
                if self._rules_stale():
                    raise VetRulesChanged(
                        f"run {run_dir.run_id} has vetting progress made with an older set of "
                        "checks that a new start would delete; to throw it away and start over "
                        f"add --restart to the command: {self.resume_hint.removesuffix(' --resume')}"
                        " --restart"
                    )
                raise VetProgressExists(
                    f"run {run_dir.run_id} already has vetting progress that a new start would "
                    f"delete; continue it with: {self.resume_hint} -- or add --restart to throw "
                    "the progress away and start over"
                )
            _reset_jobs(run_dir.jobs_path, STAGE_ORDER)
        self._restore_leads()
        search_path = run_dir.config_path if run_dir.config_path.is_file() else None
        if search_path is not None:
            try:
                self.differing = _differing_sections(self.cfg, _load_config(search_path))
            except Exception as exc:
                log.warning("vet.run_config_unreadable", path=str(search_path), error=str(exc))
                search_path = None
        if self.differing:
            log.warning(
                "vet.search_config_differs",
                sections=self.differing,
                note="light curves are rebuilt with the settings stored in the run",
            )
        # The helpers share one download limit through a ledger folder (one per command),
        # instead of each getting an equal slice: with slices, one helper handed the big
        # files stopped the stage while the total was well under the limit (bug #8).
        ledger = run_dir.root / "download_ledger" / f"{os.getpid()}-{int(time.time())}"
        os.environ[LEDGER_ENV] = str(ledger)
        worker_cfg = self.cfg
        config_path = run_dir.root / VET_CONFIG_NAME
        atomic_write_text(config_path, worker_cfg.to_yaml())
        self.params = {
            "run_root": str(run_dir.root),
            "run_id": run_dir.run_id,
            "config_path": str(config_path),
            "search_config_path": str(search_path if search_path is not None else config_path),
            "known_dir": str(run_dir.root / KNOWN_DIR_NAME),
        }
        if self.services is not None:
            if self.in_process:
                _INJECTED[str(run_dir.root)] = self.services
            else:
                log.warning("vet.injected_services_ignored", note="only used for in-process runs")

    def _rules_stale(self) -> bool:
        if not _has_vet_progress(self.run_dir.jobs_path):
            return False
        stored = _read_state(self.run_dir.root / VET_STATE_NAME).get("rules_version")
        return stored != VET_RULES_VERSION

    def _check_rules(self) -> None:
        if not self._rules_stale():
            return
        fresh = f"{self.resume_hint.removesuffix(' --resume')} --restart"
        raise VetRulesChanged(
            f"run {self.run_dir.run_id} was partly vetted with an older set of checks, and "
            "continuing it would mix old and new results in one table. Start the vetting over "
            f"with: {fresh}"
        )

    def _stage0(self) -> None:
        run_dir, cfg = self.run_dir, self.cfg
        every = read_events(run_dir.events_path)
        every.sort(key=lambda e: (e.tic_id, e.sector, e.rank_in_star, e.event_id))
        self.star_events = {}
        for event in every:
            self.star_events.setdefault((event.tic_id, event.sector), []).append(event)
        events = [event for event in every if event.above_threshold]
        sectors = sorted({event.sector for event in events})
        if len(sectors) > 1:
            raise ValueError(f"a vetting run covers one sector, found events from {sectors}")
        self.events = {event.event_id: event for event in events}
        self.order = [event.event_id for event in events]
        stars_frame = (
            pd.read_parquet(run_dir.stars_path) if run_dir.stars_path.is_file() else pd.DataFrame()
        )
        camera_ccd: dict[int, tuple[int, int]] = {}
        for record in stars_frame.to_dict("records"):
            tic = int(record["tic_id"])
            self.stars[tic] = {key: _number(record.get(key)) for key in STAR_FIELDS}
            name = record.get("file_name")
            if isinstance(name, str) and name:
                self.star_names[tic] = name
            camera, ccd = _number(record.get("camera")), _number(record.get("ccd"))
            if camera is not None and ccd is not None:
                camera_ccd[tic] = (int(camera), int(ccd))
        if run_dir.manifest_subset_path.is_file():
            subset = pd.read_parquet(run_dir.manifest_subset_path)
            for record in subset.to_dict("records"):
                file_tic, file_sector = record.get("tic_id"), record.get("sector")
                if (
                    file_tic is not None
                    and file_sector is not None
                    and not pd.isna(file_tic)
                    and not pd.isna(file_sector)
                ):
                    self.files[(int(file_tic), int(file_sector))] = str(record["path"])
        self.results = {event_id: {} for event_id in self.order}
        for row in read_vetting(run_dir.tier0_path):
            if row.event_id in self.results:
                self.results[row.event_id][row.test] = row
        for event in events:
            present = self.results[event.event_id]
            if not any(spec.name in present for spec in _specs_of_tier(0)):
                self.n_missing_tier0 += 1
        if self.n_missing_tier0:
            log.warning("vet.tier0_missing", n_events=self.n_missing_tier0)
        for event_id, row in sector_coincidence(events, camera_ccd, cfg).items():
            if event_id in self.results:
                self.results[event_id][row.test] = row
        subset = (
            pd.read_parquet(run_dir.manifest_subset_path)
            if run_dir.manifest_subset_path.is_file()
            else pd.DataFrame()
        )
        ensemble = self._ensemble(sectors[0] if sectors else None, stars_frame, subset)
        self.ensemble_state = "unavailable" if ensemble is None else "ready"
        if ensemble is None and cfg.vetting.codip.enabled:
            self._say(
                "WARNING: the sector ensemble of light curves could not be built, so the "
                "same-detector co-dip check is not run and no dip can become a strict lead "
                "in this run. See the log for the reason."
            )
            log.warning("vet.codip_unavailable", run_id=run_dir.run_id)
        for event_id, row in codip_rows(events, ensemble, cfg.vetting.codip).items():
            if event_id in self.results:
                self.results[event_id][row.test] = row
        for event_id, row in recovery_rows(events, ensemble, cfg.vetting.flux_recovery).items():
            if event_id in self.results:
                self.results[event_id][row.test] = row
        del ensemble
        n_crowded = apply_crowding(self.results, time_crowding(events, cfg))
        log.info("vet.time_crowding", n_flagged=n_crowded)
        exclusions = load_exclusions(cfg.data.root)
        n_companions = apply_stellar_companions(
            self.results, stellar_companions(events, self.results, exclusions)
        )
        log.info("vet.stellar_companions", n_flagged=n_companions, n_excluded_stars=len(exclusions))
        n_leaks = apply_neighbour_leaks(self.results, neighbour_leaks(events, self.stars))
        log.info("vet.neighbour_leaks", n_flagged=n_leaks)
        sector = sectors[0] if sectors else self._sector_from_file()
        if self.services is not None:
            self.known, self.missing_tables = self.services.known, []
        elif sector is not None:
            self.known, self.missing_tables = load_known_sources(cfg, sector)
        _persist_known(run_dir.root / KNOWN_DIR_NAME, self.known, self.missing_tables)
        self._compute_flags()
        self.reached_tier = 0
        verdicts = self._verdicts()
        log.info(
            "vet.tier0",
            n_events=len(events),
            n_rejected=sum(1 for v in verdicts.values() if v.verdict == "rejected"),
            n_known_tables=len(SOURCE_NAMES) - len(self.missing_tables),
        )

    def _ensemble(
        self, sector: int | None, stars: pd.DataFrame, subset: pd.DataFrame
    ) -> Ensemble | None:
        if not self.cfg.vetting.codip.enabled or sector is None:
            return None
        path = self.run_dir.root / ENSEMBLE_NAME
        if path.is_file():
            try:
                return read_ensemble(path)
            except (OSError, ValueError, KeyError) as exc:
                log.warning("vet.ensemble_unreadable", path=str(path), error=str(exc))
        try:
            files = star_files_from_run(stars, subset, sector)
            time_range = time_range_from_stars(stars)
        except (ValueError, KeyError) as exc:
            log.warning("vet.ensemble_skipped", error=str(exc))
            return None
        if not files:
            log.warning("vet.ensemble_skipped", error="no light-curve files listed for the run")
            return None
        self._say(
            f"Reading all {len(files):,} light curves of sector {sector} once, to compare every "
            f"dip with the other stars on the same detector (this takes a while)."
        )

        def progress(done: int, total: int) -> None:
            self._say(f"  compared {done:,} of {total:,} light curves")

        try:
            ensemble = build_ensemble(
                sector,
                files,
                self.cfg.ingest.quality_bitmask,
                time_range=time_range,
                progress=progress,
            )
        except Exception as exc:
            if _is_drive_error(exc):
                raise
            log.warning("vet.ensemble_failed", error=repr(exc))
            return None
        try:
            write_ensemble(ensemble, path)
        except OSError as exc:
            log.warning("vet.ensemble_not_saved", path=str(path), error=str(exc))
        return ensemble

    def _sector_from_file(self) -> int | None:
        path = self.run_dir.sector_path
        if not path.is_file():
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8")).get("sector")
        except (OSError, ValueError):
            return None
        return int(value) if isinstance(value, int) else None

    def _compute_flags(self) -> None:
        events = [self.events[event_id] for event_id in self.order]
        try:
            from solo.flags import pipeline_flags

            self.flags = list(pipeline_flags(events, self.known, self.cfg))
        except Exception as exc:
            log.warning("vet.flags_unavailable", error=repr(exc))
            self.flags = []

    def _verdicts(self) -> dict[str, Verdict]:
        return {
            event_id: decide(self.events[event_id], list(self.results[event_id].values()))
            for event_id in self.order
        }

    def _candidates(self, stage: str) -> tuple[list[EventRecord], list[EventRecord]]:
        verdicts = self._verdicts()
        skipped = {"rejected", "known"} if stage in HEAVY_STAGES else {"rejected"}
        pool = [
            self.events[event_id]
            for event_id in self.order
            if self.vet_all or verdicts[event_id].verdict not in skipped
        ]
        cap = int(getattr(self.cfg.vetting.caps, STAGE_CAP_FIELD[stage]))
        if stage == STAGE_T2:
            clean = {
                e.event_id
                for e in pool
                if verdicts[e.event_id].verdict == "survivor"
                and self._clean_before_pixels(e.event_id)
            }
            pool.sort(key=lambda e: (e.event_id not in clean, -e.snr_emp, e.event_id))
            cap = max(cap, len(clean))
            log.info("vet.pixel_candidates", n_otherwise_clean=len(clean), cap=cap)
        else:
            pool.sort(key=lambda e: (-e.snr_emp, e.event_id))
        kept, dropped = pool[:cap], pool[cap:]
        self.caps_info[stage] = {"cap": cap, "eligible": len(pool), "dropped": len(dropped)}
        if dropped:
            log.warning(
                "vet.cap_hit", stage=stage, cap=cap, eligible=len(pool), dropped=len(dropped)
            )
        self.cap_dropped[stage] = {event.event_id for event in dropped}
        return kept, dropped

    def _clean_before_pixels(self, event_id: str) -> bool:
        event = self.events.get(event_id)
        rows = self.results.get(event_id, {})
        if event is None:
            return False
        if event.snr_emp < self.cfg.search.snr_threshold + LEAD_SNR_MARGIN:
            return False
        shape = event.level1_shape
        return lead_clean(
            {test: row.status for test, row in rows.items()},
            ingress_frac=shape.get("trap_ingress_frac"),
            dbic_u_v=shape.get("dbic_u_v"),
            radius_rsun=self.stars.get(event.tic_id, {}).get("radius_rsun"),
            depth_ppm=event.depth_ppm,
            coverage_frac=event.coverage_frac,
        )

    def _items(self, kept: Sequence[EventRecord]) -> list[JobItem]:
        by_star: dict[tuple[int, int], list[EventRecord]] = {}
        for event in kept:
            by_star.setdefault((event.tic_id, event.sector), []).append(event)
        items: list[JobItem] = []
        for (tic, sector), chosen in by_star.items():
            payload: dict[str, Any] = {
                "event_ids": [event.event_id for event in chosen],
                "events": [
                    _event_dump(self.events.get(event.event_id, event))
                    for event in self.star_events.get((tic, sector), chosen)
                ],
                "star": self.stars.get(tic, {}),
            }
            path = self.files.get((tic, sector))
            if path:
                payload["file"] = path
                payload["file_name"] = Path(path).name
            elif tic in self.star_names:
                payload["file_name"] = self.star_names[tic]
            items.append(JobItem(tic_id=tic, sector=sector, payload=payload))
        return items

    def _plan_bytes(self, stage: str, items: Sequence[JobItem]) -> tuple[int, str]:
        if stage == STAGE_T2:
            with Manifest(self.cfg.data.root) as manifest:
                missing = sum(
                    1
                    for item in items
                    if manifest.lookup(
                        tic_id=item.tic_id,
                        sector=item.sector,
                        author="SPOC",
                        cadence_s=120.0,
                        product="tp",
                    )
                    is None
                )
            return missing * TPF_BYTES, f"{missing} target pixel file(s)"
        if stage == STAGE_T3:
            count = len(items) * TYPICAL_OTHER_SECTORS
            return count * LIGHTCURVE_BYTES, f"up to about {count} other-sector light curve(s)"
        return 0, ""

    def _announce_plan(self, stage: str, items: Sequence[JobItem]) -> None:
        estimate, what = self._plan_bytes(stage, items)
        if estimate <= PLAN_MIN_BYTES:
            return
        from solo.data.guard import drive_status

        status = drive_status(self.cfg)
        drive = (
            f" (drive {status.expected_label or status.found_label})" if status.found_label else ""
        )
        ceiling = float(self.cfg.data.max_auto_download_gb)
        line = (
            f"{stage}: {what}, about {estimate / GB:.1f} GB, to {self.cfg.data.root}{drive}; "
            f"automatic downloads are limited to {ceiling:.1f} GB per command"
        )
        if estimate > ceiling * GB:
            line += (
                " and this plan exceeds it: the stage pauses when the limit is reached "
                "(raise data.max_auto_download_gb to allow more)"
            )
        if stage == STAGE_T2:
            line += (
                ". That size assumes ordinary stars; a very bright star's pixel file can be "
                "over 1 GB, so each file's real size is checked against the limit before it "
                "is downloaded"
            )
        stage_info = self.stage_info.setdefault(stage, {})
        stage_info["planned_download_bytes"] = int(estimate)
        log.info("vet.download_plan", stage=stage, plan=line)
        if self.announce is not None:
            self.announce(line)

    def _make_runner(self, stage: str, workers: int) -> JobRunner:
        return JobRunner(
            self.run_dir.jobs_path,
            workers=1 if self.in_process else max(1, workers),
            max_attempts=2,
            numba_threads_per_worker=1,
            item_timeout_s=None if self.in_process else ITEM_TIMEOUT_S[stage],
        )

    def _stage_position(self, stage: str) -> tuple[int, int]:
        active = [name for name in STAGE_ORDER if STAGE_TIER[name] <= self.max_tier]
        return active.index(stage) + 1, len(active)

    def _say(self, line: str) -> None:
        if self.announce is not None:
            self.announce(line)

    def _progress_callback(
        self,
        stage: str,
        baseline: int,
        runner: JobRunner | None = None,
        keys: Collection[tuple[int, int]] = (),
    ) -> Callable[[JobSummary], None]:
        position, total_stages = self._stage_position(stage)
        started = time.monotonic()
        last = [-ANNOUNCE_EVERY_S]

        def report(summary: JobSummary) -> None:
            elapsed = time.monotonic() - started
            if elapsed - last[0] < ANNOUNCE_EVERY_S:
                return
            last[0] = elapsed
            finished = summary.done + summary.failed + summary.skipped
            total = finished + summary.pending + summary.running
            pct = int(100 * finished / total) if total else 100
            remaining = summary.pending + summary.running
            if self.announce is not None:
                fresh = finished - baseline
                if remaining == 0:
                    tail = "Finished."
                elif fresh >= MIN_ITEMS_FOR_ETA and elapsed > 0:
                    eta_min = remaining / (fresh * 60.0 / elapsed)
                    tail = (
                        "Less than a minute left."
                        if eta_min < 1
                        else f"About {english_duration(eta_min)} left."
                    )
                else:
                    tail = "Still working out how long it will take."
                if summary.failed:
                    noun = "star" if summary.failed == 1 else "stars"
                    problems = f"{summary.failed:,} {noun} hit a problem."
                else:
                    problems = "No problems so far."
                stamp = datetime.now().strftime("%H:%M")
                self.announce(
                    f"[{stamp}] Vetting stage {position} of {total_stages}: {finished:,} of "
                    f"{total:,} stars done ({pct}%). {tail} {problems}"
                )
            if runner is not None:
                self._live_progress(stage, runner, set(keys), pct, remaining)

        return report

    def _live_guard(self, work: Callable[[], None]) -> None:
        try:
            work()
        except Exception as exc:
            log.warning("vet.findings_failed", error=repr(exc))

    def _live_cfg(self) -> SoloConfig:
        if self.live.search_cfg is None:
            self.live.search_cfg = run_search_config(self.run_dir, self.cfg)
        return self.live.search_cfg

    def _live_inverted(self) -> pd.DataFrame | None:
        if not self.live.inverted_loaded:
            self.live.inverted = findings.load_inverted(self.run_dir.events_inverted_path)
            self.live.inverted_loaded = True
        return self.live.inverted

    def _live_parsed(
        self, stage: str, tic: int, sector: int, result: Mapping[str, Any]
    ) -> list[VettingResult]:
        key = (stage, tic, sector)
        cached = self.live.parsed.get(key)
        if cached is None:
            cached = [VettingResult.model_validate(raw) for raw in result.get("results", [])]
            self.live.parsed[key] = cached
        return cached

    def _interim_rows(
        self, stage: str, runner: JobRunner, keys: Collection[tuple[int, int]]
    ) -> dict[str, dict[str, VettingResult]]:
        rows = {event_id: dict(found) for event_id, found in self.results.items()}
        for tic, sector, result in runner.results(stage):
            if (tic, sector) not in keys or result.get("blocked"):
                continue
            for row in self._live_parsed(stage, tic, sector, result):
                if row.event_id in rows and _spec_tier(row.test) <= self.max_tier:
                    rows[row.event_id][row.test] = row
        return rows

    def _live_state(
        self, rows: Mapping[str, Mapping[str, VettingResult]]
    ) -> tuple[findings.Tally, list[findings.Lead], dict[str, Verdict]]:
        verdicts = findings.decide_all(self.events, rows)
        tally = findings.tally_verdicts(verdicts)
        leads: list[findings.Lead] = []
        self.live.leads_note = None
        if self.missing_tables:
            self.live.leads_note = (
                "leads are not announced because some catalogue lists could not be loaded"
            )
            return tally, leads, verdicts
        try:
            flags = {flag.event_id: flag for flag in self.flags}
            leads = findings.select_leads(
                self.events,
                rows,
                verdicts,
                flags,
                self.stars,
                self._live_cfg(),
                self._live_inverted(),
            )
        except Exception as exc:
            log.warning("vet.findings_failed", step="leads", error=repr(exc))
            self.live.leads_note = "possible leads could not be worked out this time"
        return tally, leads, verdicts

    def _popup_due(self, kind: str, now: float) -> bool:
        last = self.live.popup_at.get(kind)
        return last is None or now - last >= LEAD_POPUP_EVERY_S

    def _live_pop_ups(
        self,
        leads: Sequence[findings.Lead],
        verdicts: Mapping[str, Verdict],
        rows: Mapping[str, Mapping[str, VettingResult]],
    ) -> None:
        live = self.live
        now = time.monotonic()
        current = {lead.event_id for lead in leads}
        fresh = [lead for lead in leads if lead.event_id not in live.announced]
        if fresh and self._popup_due("vet_lead", now):
            title, message = findings.lead_popup(fresh, len(leads))
            _notify(
                self.cfg,
                "vet_lead",
                title,
                message,
                run_id=self.run_dir.run_id,
                event_ids=[lead.event_id for lead in fresh],
                n_leads=len(leads),
            )
            live.popup_at["vet_lead"] = now
            for lead in fresh:
                live.announced[lead.event_id] = lead
            self._save_leads()
        gone = [
            (lead, findings.lost_reason(verdicts.get(event_id)))
            for event_id, lead in live.announced.items()
            if event_id not in current
            and findings.ruled_out(verdicts.get(event_id), rows.get(event_id, {}))
        ]
        if gone and self._popup_due("vet_lead_lost", now):
            title, message = findings.lost_popup(gone)
            _notify(
                self.cfg,
                "vet_lead_lost",
                title,
                message,
                run_id=self.run_dir.run_id,
                event_ids=[lead.event_id for lead, _ in gone],
            )
            live.popup_at["vet_lead_lost"] = now
            for lead, _ in gone:
                del live.announced[lead.event_id]
            self._save_leads()

    def _save_leads(self) -> None:
        path = self.run_dir.root / LEADS_STATE_NAME
        payload = {key: asdict(lead) for key, lead in self.live.announced.items()}
        try:
            atomic_write_text(path, json.dumps(payload, indent=1))
        except OSError as exc:
            log.warning("vet.leads_save_failed", error=repr(exc))

    def _restore_leads(self) -> None:
        path = self.run_dir.root / LEADS_STATE_NAME
        self.live.announced = {}
        if not path.is_file():
            return
        if not self.resume:
            try:
                path.unlink()
            except OSError as exc:
                log.warning("vet.leads_reset_failed", error=repr(exc))
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.live.announced = {str(key): findings.Lead(**value) for key, value in raw.items()}
        except (OSError, ValueError, TypeError) as exc:
            log.warning("vet.leads_restore_failed", error=repr(exc))

    def _live_say(self, text: str, *, stage_end: bool = False) -> None:
        live = self.live
        live.lines += 1
        unseen = stage_end and not live.printed
        if unseen or text != live.text or live.lines >= FINDINGS_EVERY_LINES:
            self._say(text)
            live.text = text
            live.lines = 0
            live.printed = True

    def _live_progress(
        self,
        stage: str,
        runner: JobRunner,
        keys: Collection[tuple[int, int]],
        pct: int,
        remaining: int,
    ) -> None:
        def work() -> None:
            rows = self._interim_rows(stage, runner, keys)
            tally, leads, verdicts = self._live_state(rows)
            if self.live.leads_note is None:
                self._live_pop_ups(leads, verdicts, rows)
            self._live_say(findings.console_line(tally, leads, self.live.leads_note))
            now = time.monotonic()
            if remaining and now - self.live.heartbeat_at >= HEARTBEAT_EVERY_S:
                position, total_stages = self._stage_position(stage)
                _notify(
                    self.cfg,
                    "vet_heartbeat",
                    "Vetting is still running",
                    findings.heartbeat_message(position, total_stages, pct, tally, len(leads)),
                    run_id=self.run_dir.run_id,
                    stage=stage,
                    percent=pct,
                    n_rejected=tally.rejected,
                    n_standing=tally.standing,
                    n_leads=len(leads),
                )
                self.live.heartbeat_at = now

        self._live_guard(work)

    def _live_stage0(self) -> None:
        def work() -> None:
            tally = findings.tally_verdicts(findings.decide_all(self.events, self.results))
            line = findings.stage0_line(tally)
            self._say(line)
            self.live.text = line
            self.live.lines = 0

        self._live_guard(work)

    def _live_stage_end(self) -> str:
        sentence = ""

        def work() -> None:
            nonlocal sentence
            tally, leads, verdicts = self._live_state(self.results)
            if self.live.leads_note is None:
                self._live_pop_ups(leads, verdicts, self.results)
            self._live_say(
                findings.console_line(tally, leads, self.live.leads_note), stage_end=True
            )
            sentence = findings.stage_done_sentence(tally, len(leads))

        self._live_guard(work)
        self.live.parsed.clear()
        self.live.printed = False
        self.live.heartbeat_at = time.monotonic()
        return sentence

    def _prepare_local_asteroids(self) -> None:
        if self.cfg.vetting.asteroid.provider != "local":
            return
        if (self.run_dir.root / CONES_NAME).is_file():
            return
        self._say("Working out where known asteroids were from the Minor Planet Center orbit list.")
        summary = precompute_asteroids(self.run_dir, self.cfg)
        self._say(
            f"{summary['n_cones']:,} sky checks against {summary['n_orbits']:,} asteroid orbits, "
            f"{summary['n_hits']:,} asteroid positions inside them, {summary['seconds']:.0f} s."
        )

    def _run_stage(self, stage: str) -> None:
        if stage == STAGE_L2:
            self._warm_limb_darkening()
        kept, _ = self._candidates(stage)
        items = self._items(kept)
        position, total_stages = self._stage_position(stage)
        self._say(
            f"Vetting stage {position} of {total_stages}: {STAGE_TITLES[stage]}. "
            f"{len(kept):,} events across {len(items):,} stars."
        )
        self._announce_plan(stage, items)
        info: dict[str, Any] = {
            "tier": STAGE_TIER[stage],
            "events": len(kept),
            "items": len(items),
            "done": 0,
            "failed": 0,
            "pending": 0,
        }
        self.stage_info[stage] = info
        if not items:
            log.info("vet.stage_empty", stage=stage)
            self._finish_stage(stage)
            return
        workers = self.workers if stage in CPU_STAGES else self.network_workers
        keys = {(item.tic_id, item.sector) for item in items}
        started = time.monotonic()
        self.live.heartbeat_at = started
        runner = self._make_runner(stage, workers)
        try:
            runner.submit(stage, items, WORKER_PATHS[stage], self.params, job_id=stage)
            if stage == STAGE_T1:
                self._prepare_local_asteroids()
            if self.resume:
                info["retried"] = _retry_unfinished(self.run_dir.jobs_path, stage, keys)
            before = runner.status(stage)
            baseline = before.done + before.failed + before.skipped
            kwargs: dict[str, Any] = {
                "progress_every_s": self.progress_every_s,
                "progress": self._progress_callback(stage, baseline, runner, keys),
            }
            summary = runner.resume(stage, **kwargs) if self.resume else runner.run(stage, **kwargs)
            results = {
                (tic, sector): result
                for tic, sector, result in runner.results(stage)
                if (tic, sector) in keys
            }
            failures = {
                (tic, sector): _error_tail(error)
                for tic, sector, error in runner.failures(stage)
                if (tic, sector) in keys
            }
        finally:
            runner.close()
        info.update(
            {
                "done": int(summary.done),
                "failed": int(summary.failed),
                "pending": int(summary.pending),
                "elapsed_s": round(time.monotonic() - started, 1),
                "compute_s": round(float(getattr(summary, "compute_s", 0.0)), 1),
            }
        )
        self.stage_failures[stage] = {tic: msg for (tic, _sector), msg in failures.items()}
        if failures:
            log.warning("vet.stage_failures", stage=stage, n_failed=len(failures))
        results, requeued, screened = self._screen(stage, len(items), results)
        if requeued:
            info["done"] = max(0, int(info["done"]) - requeued)
            info["pending"] = int(info["pending"]) + requeued
            info["requeued"] = requeued
        self._merge(stage, results)
        summary_sentence = self._live_stage_end()
        pause = screened
        if bool(getattr(summary, "paused", False)):
            reason = str(getattr(summary, "pause_reason", "")) or "the data drive is not connected"
            pause = (PAUSE_DRIVE, reason)
        if pause is not None:
            self._pause(pause[0], pause[1], stage)
        else:
            self._finish_stage(stage)
            _notify(
                self.cfg,
                "vet_stage_done",
                f"Vetting stage {position} of {total_stages} finished",
                findings.fit(
                    f"Finished {STAGE_TITLES[stage]}."
                    + (f" {info['failed']} stars had problems." if info.get("failed") else "")
                    + (f" {summary_sentence}" if summary_sentence else "")
                ),
                run_id=self.run_dir.run_id,
                stage=stage,
            )

    def _finish_stage(self, stage: str) -> None:
        self.completed_stages.append(stage)
        self.reached_tier = max(self.reached_tier, STAGE_TIER[stage] if stage != STAGE_L2 else 1)

    def _warm_limb_darkening(self) -> None:
        try:
            from solo.stages.s3_search.evidence import limb_darkening

            limb_darkening(5800.0, 4.4, self.cfg)
        except Exception as exc:
            if _is_drive_error(exc):
                raise
            log.warning("vet.limb_darkening_warmup_failed", error=repr(exc))

    def _screen(
        self, stage: str, n_items: int, results: dict[tuple[int, int], dict[str, Any]]
    ) -> tuple[dict[tuple[int, int], dict[str, Any]], int, tuple[str, str] | None]:
        blocked = {key: res for key, res in results.items() if res.get("blocked")}
        flagged = {
            key: list(res["inconclusive"])
            for key, res in results.items()
            if res.get("inconclusive")
        }
        requeue: set[tuple[int, int]] = set()
        kind = ""
        reason = ""
        if blocked:
            requeue |= set(blocked)
            kind = PAUSE_BLOCKED
            first = blocked[sorted(blocked)[0]]
            detail = str(first.get("message") or first.get("blocked"))
            reason = f"downloads blocked for {len(blocked)} star(s): {detail}"
        if len(flagged) >= OUTAGE_MIN_STARS and len(flagged) >= OUTAGE_FRACTION * n_items:
            requeue |= set(flagged)
            names = sorted({name for value in flagged.values() for name in value})
            if not kind:
                kind = PAUSE_SERVICE
                reason = (
                    f"{', '.join(names)} unavailable for {len(flagged)} of {n_items} stars; "
                    "resume when the service is back"
                )
        if not requeue:
            return results, 0, None
        _requeue_items(self.run_dir.jobs_path, stage, sorted(requeue))
        kept = {key: res for key, res in results.items() if key not in requeue}
        return kept, len(requeue), (kind, reason)

    def _pause(self, kind: str, reason: str, stage: str) -> None:
        self.paused = True
        self.pause_kind = kind
        self.pause_reason = reason
        self.stage_info.setdefault(stage, {})["paused"] = True
        log.error("vet.paused", stage=stage, kind=kind, reason=reason)
        hint = self.resume_hint
        _notify(
            self.cfg,
            "job_paused",
            f"Vetting paused at {stage}",
            f"{reason}. Run: {hint}",
            level="action_needed",
            run_id=self.run_dir.run_id,
            stage=stage,
            pause_kind=kind,
            resume_hint=hint,
        )

    def _merge(self, stage: str, results: dict[tuple[int, int], dict[str, Any]]) -> None:
        wanted = {event_id for event_id in self.order}
        n_rows = 0
        for result in results.values():
            for raw in result.get("results", []):
                row = VettingResult.model_validate(raw)
                if row.event_id in wanted and _spec_tier(row.test) <= self.max_tier:
                    self.results[row.event_id][row.test] = row
                    n_rows += 1
            for raw in result.get("events", []):
                event = EventRecord.model_validate(raw)
                if event.event_id in wanted:
                    self.events[event.event_id] = event
        downloaded = sum(int(result.get("bytes", 0) or 0) for result in results.values())
        self.stage_info.setdefault(stage, {})["bytes_downloaded"] = downloaded
        self.stage_info[stage]["rows"] = n_rows

    def _fill_specs(self, tier: int) -> list[TestSpec]:
        specs = _specs_of_tier(tier)
        if tier == VARIABILITY_SPEC.tier and STAGE_VAR in self.stage_info:
            specs.extend(STAGE_VAR_SPECS)
        return specs

    def _fill_rows(self) -> list[VettingResult]:
        filled: list[VettingResult] = []
        for event_id in self.order:
            event = self.events[event_id]
            present = self.results[event_id]
            for tier in range(0, self.reached_tier + 1):
                for spec in self._fill_specs(tier):
                    if spec.name in present:
                        continue
                    filled.append(_not_run_row(event, spec, self._fill_note(event, spec, present)))
        return filled

    def _fill_note(
        self, event: EventRecord, spec: TestSpec, present: Mapping[str, VettingResult]
    ) -> str:
        if spec.name == "sector_coincidence":
            return "sector-level result missing"
        if spec.name in STAGE_VAR_TESTS:
            earlier = [
                row
                for row in present.values()
                if row.test not in STAGE_VAR_TESTS and _spec_tier(row.test) <= spec.tier
            ]
            return self._stage_note(event, STAGE_VAR, earlier)
        if spec.tier == 0:
            return "tier-0 result missing"
        earlier = [row for row in present.values() if _spec_tier(row.test) < spec.tier]
        stage = {1: STAGE_T1, 2: STAGE_T2, 3: STAGE_T3}.get(spec.tier)
        return self._stage_note(event, stage, earlier)

    def _stage_note(
        self, event: EventRecord, stage: str | None, earlier: Sequence[VettingResult]
    ) -> str:
        if not self.vet_all and earlier:
            verdict = decide(event, earlier)
            if verdict.verdict == "rejected":
                return f"{CASCADE_NOTE} at {verdict.stopped_at}"
            if verdict.verdict == "known" and stage in HEAVY_STAGES:
                return KNOWN_NOTE
        if stage is not None and event.event_id in self.cap_dropped.get(stage, set()):
            return CAP_NOTE
        failed = self.stage_failures.get(stage or "", {}).get(event.tic_id)
        if failed:
            return f"vetting worker failed: {failed}"
        return "not completed"

    def _persist(self) -> None:
        try:
            self._write_outputs()
        except OSError:
            _drive_check(self.cfg, f"vet run {self.run_dir.run_id}", self.resume_hint)
            raise

    def _write_outputs(self) -> None:
        run_dir = self.run_dir
        real = [
            self.results[event_id][test]
            for event_id in self.order
            for test in self.results[event_id]
        ]
        table = [
            row.model_copy(update={"rules_tag": VET_RULES_TAG}) for row in real + self._fill_rows()
        ]
        self.not_run_counts = Counter(
            row.test
            for row in table
            if row.status == "not_run" and not row.note.startswith(CASCADE_NOTE)
        )
        if self.not_run_counts:
            log.warning("vet.not_run", counts=dict(self.not_run_counts))
        verdicts = self._verdicts()
        write_vetting(table, run_dir.vetting_path)
        write_verdicts(
            [
                verdicts[event_id].model_copy(update={"rules_tag": VET_RULES_TAG})
                for event_id in self.order
            ],
            run_dir.verdicts_path,
        )
        write_events(
            [self.events[event_id] for event_id in self.order],
            run_dir.enriched_events_path,
            run_id=run_dir.run_id,
        )
        write_flags(self.flags, run_dir.flags_path)
        atomic_write_text(run_dir.root / VET_STATE_NAME, json.dumps(self._state(), indent=1))

    def _state(self) -> dict[str, Any]:
        return {
            "run_id": self.run_dir.run_id,
            "rules_version": VET_RULES_VERSION,
            "rules_tag": VET_RULES_TAG,
            "ensemble": getattr(self, "ensemble_state", ""),
            "max_tier": self.max_tier,
            "vet_all": self.vet_all,
            "started_at": self.started_at,
            "updated_at": _utc_now(),
            "completed_stages": list(self.completed_stages),
            "reached_tier": self.reached_tier,
            "paused": self.paused,
            "pause_kind": self.pause_kind,
            "pause_reason": self.pause_reason,
            "caps": self.caps_info,
            "stages": self.stage_info,
            "missing_tables": list(self.missing_tables),
            "n_missing_tier0": self.n_missing_tier0,
            "search_sections_differing": list(self.differing),
        }

    def _counts(self) -> dict[str, Any]:
        verdicts = self._verdicts()
        labels = Counter(v.verdict for v in verdicts.values())
        failed = sum(len(failures) for failures in self.stage_failures.values())
        return {
            "run_id": self.run_dir.run_id,
            "max_tier": self.max_tier,
            "reached_tier": self.reached_tier,
            "completed_stages": list(self.completed_stages),
            "n_events": len(self.order),
            "n_survivors": labels.get("survivor", 0),
            "n_known": labels.get("known", 0),
            "n_rejected": labels.get("rejected", 0),
            "stages": self.stage_info,
            "caps": self.caps_info,
            "not_run": dict(self.not_run_counts),
            "n_failed_items": failed,
            "paused": self.paused,
            "pause_kind": self.pause_kind,
            "pause_reason": self.pause_reason,
            "missing_tables": list(self.missing_tables),
            "n_missing_tier0": self.n_missing_tier0,
        }


def _spec_tier(test: str) -> int:
    for spec in TEST_SPECS:
        if spec.name == test:
            return spec.tier
    return SUPPLEMENTARY_TIERS.get(test, MAX_TIER)


def vet_run(
    run_dir: RunDir,
    cfg: SoloConfig,
    *,
    max_tier: int = MAX_TIER,
    vet_all: bool = False,
    workers: int | None = None,
    network_workers: int = 2,
    services: VetServices | None = None,
    resume: bool = False,
    in_process: bool = False,
    progress_every_s: float = 30.0,
    announce: Callable[[str], None] | None = None,
    command_hint: str | None = None,
    restart: bool = True,
) -> dict[str, Any]:
    return _Run(
        run_dir,
        cfg,
        max_tier=max_tier,
        vet_all=vet_all,
        workers=workers,
        network_workers=network_workers,
        services=services,
        resume=resume,
        in_process=in_process,
        progress_every_s=progress_every_s,
        announce=announce,
        command_hint=command_hint,
        restart=restart,
    ).run()
