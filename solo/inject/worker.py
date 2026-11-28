from __future__ import annotations

import math
import os
import threading
import time
import traceback
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from solo.config import SoloConfig
from solo.data.cache import DataRootUnavailable
from solo.inject.hosts import ensemble_subset_name
from solo.inject.model import TransitShape, inject_file, patch_ensemble, transit_model
from solo.inject.vetting import (
    FAKE_RUN_ID,
    FakeVetting,
    offline_services,
    sibling_depth_failures,
    vet_fake,
)
from solo.io.records import read_events
from solo.io.rundir import RunDir
from solo.jobs import ItemOutcome, JobItem
from solo.logging import get_logger
from solo.models import EventRecord, VettingResult
from solo.report import noise_columns, promising_candidates
from solo.sector import _config_for, analyze_star, inverted_events
from solo.stages.s4_vetting.background import background_rows
from solo.stages.s4_vetting.binaries import load_exclusions
from solo.stages.s4_vetting.cascade import LEAD_STATUS_TESTS
from solo.stages.s4_vetting.codip import codip_rows
from solo.stages.s4_vetting.context import VetContext, detrend_for_event
from solo.stages.s4_vetting.crowding import apply_crowding, time_crowding
from solo.stages.s4_vetting.ensemble import Ensemble, read_ensemble
from solo.stages.s4_vetting.pointing import pointing_rows
from solo.stages.s4_vetting.recovery import recovery_rows
from solo.stages.s4_vetting.tier0 import run_tier0, sector_coincidence
from solo.stages.s4_vetting.tier1 import Tier1Services
from solo.stages.s4_vetting.variability import variability
from solo.stages.s4_vetting.wave import periodic_wave

log = get_logger(__name__)

__all__ = [
    "ASSUMED_PASS_TESTS",
    "LIGHT_CURVE_TESTS",
    "TRANSIT_FAMILIES",
    "inject_host",
    "light_curve_rows",
]

HOURS_PER_DAY = 24.0
MATCH_HALF_WIDTH_T14 = 0.5
TRANSIT_FAMILIES = frozenset({"box", "trapezoid"})
ASSUMED_PASS_TESTS = ("asteroid", "known_object")
LIGHT_CURVE_TESTS = (
    "systematics_window",
    "shape",
    "depth_radius",
    "flare_artifact",
    "secondary",
    "sector_coincidence",
    "variability",
    "bkg_excursion",
    "sap_concordance",
    "dump_jitter",
    "periodic_wave",
    "codip",
    "flux_recovery",
)
DRIVE_ERRORS = (DataRootUnavailable,)
MAX_ENSEMBLES = 6
SCRATCH_DIR = "scratch"
ENSEMBLE_DIR = "ensembles"

_LOCK = threading.RLock()
_ENSEMBLES: OrderedDict[str, Ensemble] = OrderedDict()
_SECTOR_EVENTS: dict[str, tuple[list[EventRecord], dict[int, tuple[int, int]]]] = {}
_SERVICES: dict[str, tuple[Tier1Services, dict[int, str]]] = {}
FULL_TESTS = (*LIGHT_CURVE_TESTS, "stellar_companion", *ASSUMED_PASS_TESTS, "neighbours")


def _ensemble(out_dir: Path, sector: int, camera: int, ccd: int) -> Ensemble | None:
    path = Path(out_dir) / ENSEMBLE_DIR / ensemble_subset_name(sector, camera, ccd)
    key = str(path)
    with _LOCK:
        cached = _ENSEMBLES.get(key)
        if cached is not None:
            _ENSEMBLES.move_to_end(key)
            return cached
    if not path.is_file():
        return None
    loaded = read_ensemble(path)
    with _LOCK:
        _ENSEMBLES[key] = loaded
        while len(_ENSEMBLES) > MAX_ENSEMBLES:
            _ENSEMBLES.popitem(last=False)
    return loaded


def _sector_events(run_root: Path) -> tuple[list[EventRecord], dict[int, tuple[int, int]]]:
    key = str(run_root)
    with _LOCK:
        cached = _SECTOR_EVENTS.get(key)
    if cached is not None:
        return cached
    run = RunDir.open(Path(run_root).parent.parent, Path(run_root).name)
    events = [event for event in read_events(run.events_path) if event.above_threshold]
    stars = pd.read_parquet(run.stars_path, columns=["tic_id", "camera", "ccd"])
    mapping: dict[int, tuple[int, int]] = {}
    for tic, camera, ccd in zip(stars["tic_id"], stars["camera"], stars["ccd"], strict=True):
        if pd.notna(camera) and pd.notna(ccd):
            mapping[int(tic)] = (int(camera), int(ccd))
    value = (events, mapping)
    with _LOCK:
        _SECTOR_EVENTS[key] = value
    return value


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _match(
    events: Sequence[EventRecord], t0: float, t14_h: float, *, above: bool
) -> EventRecord | None:
    half = MATCH_HALF_WIDTH_T14 * t14_h / HOURS_PER_DAY
    hits = [e for e in events if e.above_threshold == above and abs(e.t0 - t0) <= half]
    if not hits:
        return None
    return max(hits, key=lambda e: e.snr_emp)


def _sector_rows(
    event: EventRecord,
    run_root: Path,
    camera: int,
    ccd: int,
    cfg: SoloConfig,
) -> dict[str, VettingResult]:
    events, mapping = _sector_events(run_root)
    others = [e for e in events if e.tic_id != event.tic_id]
    lookup = dict(mapping)
    lookup[event.tic_id] = (camera, ccd)
    same = [e for e in others if lookup.get(e.tic_id) == (camera, ccd)]
    rows: dict[str, dict[str, VettingResult]] = {event.event_id: {}}
    coincidence = sector_coincidence([*same, event], lookup, cfg).get(event.event_id)
    if coincidence is not None:
        rows[event.event_id][coincidence.test] = coincidence
    crowding = time_crowding([*others, event], cfg)
    mine = crowding.get(event.event_id)
    if mine is not None:
        apply_crowding(rows, {event.event_id: mine})
    return rows[event.event_id]


def light_curve_rows(
    event: EventRecord,
    products: Any,
    path: Path,
    cfg: SoloConfig,
    ensemble: Ensemble | None,
    run_root: Path | None,
    camera: int,
    ccd: int,
) -> dict[str, VettingResult]:
    ctx = VetContext(
        event=event,
        lc=products.lc,
        det=detrend_for_event(event, products.detrends),
        target=products.target,
        cfg=cfg,
        star_events=list(products.events),
        detrends=products.detrends,
    )
    found: list[VettingResult] = list(run_tier0(ctx))
    found.append(variability(ctx))
    found.append(periodic_wave(ctx))
    found.extend(background_rows([event], path, cfg.vetting.sap_concordance))
    found.extend(pointing_rows([event], path, cfg))
    if ensemble is not None:
        patched = patch_ensemble(ensemble, event.tic_id, path)
        found.extend(codip_rows([event], patched, cfg.vetting.codip).values())
        found.extend(recovery_rows([event], patched, cfg.vetting.flux_recovery).values())
    else:
        found.extend(codip_rows([event], None, cfg.vetting.codip).values())
        found.extend(recovery_rows([event], None, cfg.vetting.flux_recovery).values())
    rows = {row.test: row for row in found if row.event_id == event.event_id}
    if run_root is not None:
        rows.update(_sector_rows(event, run_root, camera, ccd, cfg))
    return rows


def _run_services(run_root: Path, cfg: SoloConfig) -> tuple[Tier1Services, dict[int, str]]:
    key = str(run_root)
    with _LOCK:
        cached = _SERVICES.get(key)
    if cached is not None:
        return cached
    from solo.vet import KNOWN_DIR_NAME, _read_known_dir

    known = _read_known_dir(Path(run_root) / KNOWN_DIR_NAME, None)
    value = (offline_services(cfg, known), load_exclusions(cfg.data.root))
    with _LOCK:
        _SERVICES[key] = value
    return value


def _real_overlap(run_root: Path, tic_id: int, t0: float, half_d: float) -> int:
    events, _ = _sector_events(run_root)
    return sum(1 for e in events if e.tic_id == tic_id and abs(e.t0 - t0) <= half_d)


def _full_vetting(
    event: EventRecord,
    products: Any,
    path: Path,
    cfg: SoloConfig,
    ensemble: Ensemble | None,
    run_root: Path,
    camera: int,
    ccd: int,
    half_d: float,
) -> FakeVetting:
    services, exclusions = _run_services(run_root, cfg)
    return vet_fake(
        event,
        products,
        path,
        cfg,
        ensemble=patch_ensemble(ensemble, event.tic_id, path) if ensemble is not None else None,
        sector_rows=lambda e: _sector_rows(e, run_root, camera, ccd, cfg),
        siblings=sibling_depth_failures(run_root).get(event.tic_id, []),
        exclusions=exclusions,
        services=services,
        half_d=half_d,
    )


def _lead_table(
    event: EventRecord, rows: Mapping[str, VettingResult], radius_rsun: float, tmag: float
) -> pd.DataFrame:
    record: dict[str, Any] = {
        "event_id": event.event_id,
        "tic_id": event.tic_id,
        "t0": event.t0,
        "duration_h": event.duration_h,
        "depth_ppm": event.depth_ppm,
        "snr_emp": event.snr_emp,
        "tmag": tmag,
        "radius_rsun": radius_rsun,
        "verdict": "survivor",
        "spoc_tce": False,
        "toi_at_time": False,
        "qlp_public": False,
        "partial": event.partial,
        "gap_adjacent": event.gap_adjacent,
        "periodic_would_detect": None,
        "l1_trap_ingress_frac": event.level1_shape.get("trap_ingress_frac"),
        "l1_dbic_u_v": event.level1_shape.get("dbic_u_v"),
        "psf_min_required_depth": None,
    }
    for test in LEAD_STATUS_TESTS:
        row = rows.get(test)
        if row is not None:
            record[f"status_{test}"] = row.status
    for test in ASSUMED_PASS_TESTS:
        record[f"status_{test}"] = "pass"
    return pd.DataFrame([record])


def _lead_clean_lc(
    event: EventRecord,
    rows: Mapping[str, VettingResult],
    products: Any,
    cfg: SoloConfig,
    radius_rsun: float,
    tmag: float,
) -> tuple[bool, bool]:
    table = _lead_table(event, rows, radius_rsun, tmag)
    if promising_candidates(noise_columns(table, None), cfg).empty:
        return False, False
    inverted = inverted_events(products.lc, products.detrends, cfg)
    frame = pd.DataFrame([{"tic_id": e.tic_id, "t0": e.t0, "snr_emp": e.snr_emp} for e in inverted])
    full = promising_candidates(noise_columns(table, frame if not frame.empty else None), cfg)
    return True, not full.empty


def _coverage(products: Any, shape: TransitShape) -> tuple[int, int, float]:
    lc = products.lc
    model = transit_model(lc.time, shape)
    inside = model < 1.0
    n_inside = int(inside.sum())
    n_usable = int((inside & lc.usable).sum())
    return n_inside, n_usable, (n_usable / n_inside) if n_inside else 0.0


def _one(
    row: Mapping[str, Any],
    cfg: SoloConfig,
    scratch: Path,
    out_dir: Path,
    run_root: Path,
) -> dict[str, Any]:
    timings: dict[str, float] = {}
    mark = time.perf_counter()
    shape = TransitShape(
        t0=float(row["t0"]),
        k=float(row["k"]),
        b=float(row["b"]),
        t14_h=float(row["t14_h"]),
        u1=float(row["u1"]),
        u2=float(row["u2"]),
    )
    injected = inject_file(Path(str(row["file"])), scratch, shape, 0)
    timings["inject"] = time.perf_counter() - mark
    mark = time.perf_counter()
    products = analyze_star(scratch, cfg, run_id=FAKE_RUN_ID, level1=True)
    timings["search"] = time.perf_counter() - mark
    n_inside, n_usable, coverage = _coverage(products, shape)
    events = list(products.events)
    above = _match(events, shape.t0, shape.t14_h, above=True)
    below = _match(events, shape.t0, shape.t14_h, above=False)
    recovered = above is not None and above.template_family in TRANSIT_FAMILIES
    half_d = MATCH_HALF_WIDTH_T14 * shape.t14_h / HOURS_PER_DAY
    out: dict[str, Any] = {
        "injection_id": int(row["injection_id"]),
        "depth_injected_ppm": injected.depth_max * 1.0e6,
        "n_in_transit": n_inside,
        "n_in_transit_usable": n_usable,
        "coverage": coverage,
        "n_above": sum(1 for e in events if e.above_threshold),
        "n_real_overlap": _real_overlap(run_root, int(row["tic_id"]), shape.t0, half_d),
        "detected": above is not None,
        "recovered": bool(recovered),
        "below_snr": below.snr_emp if below is not None else None,
        "survives_lc_vetting": False,
        "survives_vetting": False,
        "lc_lead_core": False,
        "lc_lead": False,
        "verdict": "",
        "stopped_at": "",
        "stages_reached": "",
        "error": "",
    }
    if above is not None:
        out.update(
            {
                "event_t0": above.t0,
                "event_duration_h": above.duration_h,
                "event_depth_ppm": above.depth_ppm,
                "event_snr": above.snr_emp,
                "event_family": above.template_family,
                "event_ingress_frac": above.ingress_frac,
                "event_band_lo_h": above.scale_band_h[0] if above.scale_band_h else None,
                "event_partial": above.partial,
                "event_gap_adjacent": above.gap_adjacent,
                "l1_trap_ingress_frac": _number(above.level1_shape.get("trap_ingress_frac")),
                "l1_dbic_u_v": _number(above.level1_shape.get("dbic_u_v")),
            }
        )
    if above is not None:
        mark = time.perf_counter()
        camera, ccd = int(row["camera"]), int(row["ccd"])
        ensemble = _ensemble(out_dir, int(row["sector"]), camera, ccd)
        full = _full_vetting(above, products, scratch, cfg, ensemble, run_root, camera, ccd, half_d)
        rows = {result.test: result for result in full.rows}
        out["verdict"] = full.verdict.verdict
        out["stopped_at"] = full.verdict.stopped_at or ""
        out["stages_reached"] = ",".join(full.reached)
        out["simbad_cached"] = full.simbad_cached
        out["gaia_cached"] = full.gaia_cached
        out["survives_lc_vetting"] = recovered and full.lc_verdict.verdict != "rejected"
        out["survives_vetting"] = recovered and full.verdict.verdict != "rejected"
        for test in FULL_TESTS:
            result = rows.get(test)
            out[f"status_{test}"] = result.status if result is not None else "missing"
        out["full"] = {
            "event": full.event.model_dump(mode="json"),
            "vetting": [result.model_dump(mode="json") for result in full.rows],
            "verdict": full.verdict.model_dump(mode="json"),
        }
        timings["vet"] = time.perf_counter() - mark
        if out["survives_lc_vetting"]:
            mark = time.perf_counter()
            core, clean = _lead_clean_lc(
                full.event, rows, products, cfg, float(row["radius_rsun"]), float(row["tmag"])
            )
            out["lc_lead_core"], out["lc_lead"] = core, clean
            timings["lead"] = time.perf_counter() - mark
    out["t_total_s"] = sum(timings.values())
    for name, value in timings.items():
        out[f"t_{name}_s"] = round(value, 4)
    return out


def inject_host(item: JobItem, params: dict[str, Any]) -> ItemOutcome:
    cfg = _config_for(params)
    out_dir = Path(str(params["out_dir"]))
    roots = {int(k): Path(v) for k, v in dict(params["run_roots"]).items()}
    scratch = out_dir / SCRATCH_DIR / f"w{os.getpid()}.fits"
    results: list[dict[str, Any]] = []
    for row in item.payload["injections"]:
        try:
            results.append(_one(row, cfg, scratch, out_dir, roots[int(item.sector)]))
        except DRIVE_ERRORS:
            raise
        except Exception as exc:
            log.warning(
                "inject.failed",
                injection_id=row.get("injection_id"),
                tic_id=item.tic_id,
                error=f"{type(exc).__name__}: {exc}",
            )
            results.append(
                {
                    "injection_id": int(row["injection_id"]),
                    "error": "".join(traceback.format_exception(exc))[-2000:],
                }
            )
    return ItemOutcome(status="done", result={"injections": results})
