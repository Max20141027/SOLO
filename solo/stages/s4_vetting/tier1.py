from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy.stats import ncx2

from solo.data.asteroids_local import LocalAsteroidClient
from solo.data.clients import (
    GAIA_EPOCH_YEAR,
    TIC_EPOCH_YEAR,
    ClientError,
    GaiaClient,
    SimbadClient,
    SkybotClient,
    SkybotEpochError,
)
from solo.data.tables import BJD_OFFSET, KnownSources
from solo.logging import get_logger
from solo.models import LightCurveRecord, TargetRecord, VettingResult
from solo.models.vetting import MetricValue, VettingStatus
from solo.stages.s4_vetting.context import VetContext

log = get_logger(__name__)

__all__ = [
    "EB_OTYPE_PREFIXES",
    "Tier1Services",
    "asteroid",
    "known_object",
    "neighbours",
    "run_tier1",
]

TIER = 1
TEST_VERSION = "1"
HOURS_PER_DAY = 24.0
ARCSEC_PER_DEG = 3600.0
PPM = 1.0e6
SKYBOT_OBSERVER = "C57"
SKIPPED_MARK = "skipped after repeated failures"
MIN_EPOCH_FRACTION = 0.5
SIMBAD_RADIUS_ARCSEC = 3.0
TARGET_MATCH_ARCSEC = 10.0
MAX_PROPER_MOTION_ARCSEC_YR = 2.0
PM_MARGIN_ARCSEC = MAX_PROPER_MOTION_ARCSEC_YR * (GAIA_EPOCH_YEAR - TIC_EPOCH_YEAR)
EB_OTYPE_PREFIXES = ("EB", "Al*", "bL*", "WU*")
EB_DEPTH_RATIO_MAX = 1.5
EB_DEFAULT_SECONDARY_PHASE = 0.5
CONFIRMED_DISPOSITIONS = ("CP", "KP")
FALSE_POSITIVE_DISPOSITIONS = ("FP", "FA")
CATALOGUE_ORDER = ("toi", "ctoi", "nea", "tce")
MAX_LISTED_IDS = 5
SHAPE_RATIO_MAX = 1.5
HOST_CATALOGUES = ("toi", "ctoi", "nea")
BACKGROUND_REACH_PX = 6.5
BACKGROUND_REACH_ARCSEC = BACKGROUND_REACH_PX * 21.0
BACKGROUND_VMAG_MAX = 18.5
BACKGROUND_MARGIN_H = 1.0
MAX_ASTEROID_EPOCHS = 12
TIME_EPS_H = 1.0e-9
PSF_NO_NEIGHBOUR_DEPTH = 1.0e6
PSF_SIGMA_PX = 0.85
PSF_APERTURE_RADIUS_PX = 1.7
TARGET_APERTURE_FRACTION = 1.0 - math.exp(-2.0)
UNAVAILABLE_NOTE = "client unavailable"
SERVICE_ERRORS = (ClientError, requests.RequestException, OSError, ValueError)


@dataclass
class Tier1Services:
    known: KnownSources
    gaia: GaiaClient | None = None
    simbad: SimbadClient | None = None
    skybot: SkybotClient | LocalAsteroidClient | None = None


@dataclass(frozen=True)
class _Hit:
    catalogue: str
    ident: str
    epoch_btjd: float
    period_d: float
    predicted_btjd: float
    dt_d: float
    confirmed: bool = False
    disposition: str = ""

    @property
    def false_positive(self) -> bool:
        return self.disposition.upper() in FALSE_POSITIVE_DISPOSITIONS


@dataclass(frozen=True)
class _Planet:
    catalogue: str
    ident: str
    dt_d: float
    depth_ppm: float
    duration_h: float
    has_period: bool
    confirmed: bool

    @property
    def sort_key(self) -> tuple[bool, float]:
        return (not self.confirmed, abs(self.dt_d) if math.isfinite(self.dt_d) else math.inf)


@dataclass(frozen=True)
class _Eclipse:
    row: int
    kind: str
    predicted_btjd: float
    dt_d: float
    tolerance_d: float
    depth_ratio: float


@dataclass(frozen=True)
class _Detection:
    index: int
    hours: float
    x: float
    y: float
    vx: float
    vy: float
    dist: float


@dataclass(frozen=True)
class _Body:
    key: str
    label: str
    vmag: float
    class_name: str
    approach: float
    reach: float
    reach_hours: float


def _clean(value: Any) -> MetricValue:
    if value is None:
        return None
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        number = float(value)
        return number if math.isfinite(number) else None
    return str(value)


def _result(
    ctx: VetContext,
    test: str,
    status: VettingStatus,
    metrics: dict[str, Any],
    thresholds: dict[str, Any],
    note: str,
) -> VettingResult:
    return VettingResult(
        event_id=ctx.event.event_id,
        tic_id=ctx.event.tic_id,
        sector=ctx.event.sector,
        tier=TIER,
        test=test,
        status=status,
        metrics={key: _clean(value) for key, value in metrics.items()},
        thresholds={key: _clean(value) for key, value in thresholds.items()},
        note=note,
        test_version=TEST_VERSION,
    )


def _position(target: TargetRecord) -> tuple[float, float] | None:
    ra, dec = target.ra_deg, target.dec_deg
    if ra is None or dec is None or not (math.isfinite(ra) and math.isfinite(dec)):
        return None
    if not -90.0 <= dec <= 90.0:
        return None
    return float(ra), float(dec)


def _floats(frame: pd.DataFrame, name: str) -> np.ndarray:
    if name not in frame.columns:
        return np.full(len(frame), np.nan, dtype=np.float64)
    column = pd.to_numeric(frame[name], errors="coerce")
    return np.asarray(column.to_numpy(dtype=np.float64, na_value=np.nan), dtype=np.float64)


def _texts(frame: pd.DataFrame, name: str) -> list[str]:
    if name not in frame.columns:
        return [""] * len(frame)
    return ["" if pd.isna(v) else str(v).strip() for v in frame[name].tolist()]


def _bools(frame: pd.DataFrame, name: str) -> np.ndarray:
    if name not in frame.columns:
        return np.zeros(len(frame), dtype=bool)
    return np.asarray(frame[name].fillna(False).to_numpy(dtype=bool), dtype=bool)


def _joined(items: list[str]) -> str:
    return ",".join(items[:MAX_LISTED_IDS])


def _span(lc: LightCurveRecord) -> tuple[float, float] | None:
    if lc.time.size == 0:
        return None
    return float(lc.time[0]), float(lc.time[-1])


def _match_tolerance_d(ctx: VetContext) -> float:
    recovery = ctx.cfg.recovery
    return max(
        recovery.min_match_tolerance_d,
        recovery.match_tolerance_durations * ctx.event.duration_h / HOURS_PER_DAY,
    )


def _numbered(prefix: str, value: float) -> str:
    return f"{prefix}{value:.2f}" if math.isfinite(value) else prefix.rstrip("-")


def _labels(catalogue: str, rows: pd.DataFrame) -> list[str]:
    if catalogue == "toi":
        return [_numbered("TOI-", v) for v in _floats(rows, "toi")]
    if catalogue == "ctoi":
        return [_numbered("CTOI-", v) for v in _floats(rows, "ctoi")]
    if catalogue == "nea":
        names = _texts(rows, "pl_name")
        hosts = _texts(rows, "hostname")
        return [name or host or "NEA" for name, host in zip(names, hosts, strict=True)]
    planets = _floats(rows, "planet_number")
    sectors = _floats(rows, "sector")
    return [
        f"S{int(s):04d}-TCE{int(p)}" if math.isfinite(s) and math.isfinite(p) else "TCE"
        for s, p in zip(sectors, planets, strict=True)
    ]


def _ephemeris_offset(epoch: float, period: float, t0: float) -> tuple[float, float] | None:
    if not math.isfinite(epoch):
        return None
    if math.isfinite(period) and period > 0.0:
        predicted = epoch + round((t0 - epoch) / period) * period
    else:
        predicted = epoch
    return predicted, t0 - predicted


DISPOSITION_COLUMNS = {"toi": "tfopwg_disposition", "ctoi": "disposition"}


def _service_failed(service: str, event_id: str, error: str) -> None:
    record = log.info if SKIPPED_MARK in error else log.warning
    record(f"tier1.{service}_failed", event_id=event_id, error=error)


def _in_span(time: float, span: tuple[float, float] | None, margin: float) -> bool:
    if span is None:
        return True
    return span[0] - margin <= time <= span[1] + margin


def _scan(
    catalogue: str,
    rows: pd.DataFrame,
    t0: float,
    tolerance: float,
    span: tuple[float, float] | None,
) -> tuple[_Hit | None, float | None, list[str]]:
    labels = _labels(catalogue, rows)
    epochs = _floats(rows, "epoch_btjd")
    periods = _floats(rows, "period_d")
    confirmed = _confirmed(catalogue, rows)
    disposition_column = DISPOSITION_COLUMNS.get(catalogue)
    dispositions = _texts(rows, disposition_column) if disposition_column else [""] * len(rows)
    best: _Hit | None = None
    nearest: float | None = None
    for label, epoch, period, is_confirmed, disposition in zip(
        labels, epochs, periods, confirmed, dispositions, strict=True
    ):
        offset = _ephemeris_offset(float(epoch), float(period), t0)
        if offset is None:
            continue
        predicted, dt = offset
        if nearest is None or abs(dt) < nearest:
            nearest = abs(dt)
        if abs(dt) > tolerance or not _in_span(predicted, span, tolerance):
            continue
        if best is None or (not is_confirmed, abs(dt)) < (not best.confirmed, abs(best.dt_d)):
            best = _Hit(
                catalogue,
                label,
                float(epoch),
                float(period),
                predicted,
                dt,
                is_confirmed,
                disposition,
            )
    return best, nearest, labels


def _confirmed(catalogue: str, rows: pd.DataFrame) -> list[bool]:
    if catalogue == "nea":
        return [True] * len(rows)
    if catalogue == "toi":
        return [
            disposition.upper() in CONFIRMED_DISPOSITIONS
            for disposition in _texts(rows, "tfopwg_disposition")
        ]
    return [False] * len(rows)


def _planets(catalogue: str, rows: pd.DataFrame, t0: float) -> list[_Planet]:
    labels = _labels(catalogue, rows)
    epochs = _floats(rows, "epoch_btjd")
    periods = _floats(rows, "period_d")
    depths = _floats(rows, "depth_ppm")
    durations = _floats(rows, "duration_h")
    confirmed = _confirmed(catalogue, rows)
    disposition_column = DISPOSITION_COLUMNS.get(catalogue)
    dispositions = _texts(rows, disposition_column) if disposition_column else [""] * len(rows)
    planets: list[_Planet] = []
    for index, label in enumerate(labels):
        if dispositions[index].upper() in FALSE_POSITIVE_DISPOSITIONS:
            continue
        period = float(periods[index])
        offset = _ephemeris_offset(float(epochs[index]), period, t0)
        planets.append(
            _Planet(
                catalogue=catalogue,
                ident=label,
                dt_d=math.nan if offset is None else offset[1],
                depth_ppm=float(depths[index]),
                duration_h=float(durations[index]),
                has_period=math.isfinite(period) and period > 0.0,
                confirmed=confirmed[index],
            )
        )
    return planets


def _within_ratio(event_value: float, catalogue_value: float) -> bool:
    if not (math.isfinite(event_value) and math.isfinite(catalogue_value)):
        return False
    if event_value <= 0.0 or catalogue_value <= 0.0:
        return False
    return 1.0 / SHAPE_RATIO_MAX <= event_value / catalogue_value <= SHAPE_RATIO_MAX


def _shape_match(planets: list[_Planet], depth_ppm: float, duration_h: float) -> _Planet | None:
    matching = [
        planet
        for planet in planets
        if _within_ratio(depth_ppm, planet.depth_ppm)
        and _within_ratio(duration_h, planet.duration_h)
    ]
    return min(matching, key=lambda planet: planet.sort_key) if matching else None


def _shape_note(planet: _Planet) -> str:
    if math.isfinite(planet.dt_d):
        timing = f"timing differs by {abs(planet.dt_d):.3f} d"
    else:
        timing = "its timing is not catalogued"
    if planet.has_period:
        reason = "timing variations or an unknown period"
        return f"same depth and duration as {planet.ident}; {timing}, which can mean {reason}"
    return (
        f"same depth and duration as {planet.ident}, which has no catalogued period; "
        f"{timing}, which can mean an unknown period"
    )


def _eclipses(ctx: VetContext, eb_rows: pd.DataFrame, tolerance: float) -> list[_Eclipse]:
    t0 = ctx.event.t0
    event_depth = ctx.event.depth_ppm
    durations = ctx.cfg.recovery.match_tolerance_durations
    epochs = _floats(eb_rows, "epoch_btjd")
    periods = _floats(eb_rows, "period_d")
    phases = _floats(eb_rows, "sec_phase")
    widths = {
        "primary": _floats(eb_rows, "width_pri_h"),
        "secondary": _floats(eb_rows, "width_sec_h"),
    }
    depths = {
        "primary": _floats(eb_rows, "depth_pri_ppm"),
        "secondary": _floats(eb_rows, "depth_sec_ppm"),
    }
    found: list[_Eclipse] = []
    for row in range(len(eb_rows)):
        epoch = float(epochs[row])
        period = float(periods[row])
        if not math.isfinite(epoch):
            continue
        periodic = math.isfinite(period) and period > 0.0
        secondary_phase = float(phases[row])
        if not math.isfinite(secondary_phase):
            secondary_phase = EB_DEFAULT_SECONDARY_PHASE
        kinds = (
            [("primary", 0.0), ("secondary", secondary_phase)] if periodic else [("primary", 0.0)]
        )
        for kind, phase in kinds:
            if periodic:
                cycle = round((t0 - epoch - phase * period) / period)
                predicted = epoch + (cycle + phase) * period
            else:
                predicted = epoch
            width_h = float(widths[kind][row])
            width_d = width_h / HOURS_PER_DAY if math.isfinite(width_h) else 0.0
            depth = float(depths[kind][row])
            ratio = (
                event_depth / depth
                if math.isfinite(depth) and depth > 0.0 and math.isfinite(event_depth)
                else math.nan
            )
            found.append(
                _Eclipse(
                    row=row,
                    kind=kind,
                    predicted_btjd=predicted,
                    dt_d=t0 - predicted,
                    tolerance_d=max(tolerance, durations * width_d),
                    depth_ratio=ratio,
                )
            )
    return found


def _depth_comparable(eclipse: _Eclipse) -> bool:
    if not math.isfinite(eclipse.depth_ratio):
        return True
    return 1.0 / EB_DEPTH_RATIO_MAX <= eclipse.depth_ratio <= EB_DEPTH_RATIO_MAX


def _assess_eb(
    ctx: VetContext, eb_rows: pd.DataFrame, tolerance: float
) -> tuple[str, _Eclipse | None]:
    eclipses = _eclipses(ctx, eb_rows, tolerance)
    if not eclipses:
        return "no_ephemeris", None
    within = [e for e in eclipses if abs(e.dt_d) <= e.tolerance_d]
    matched = [e for e in within if _depth_comparable(e)]
    if matched:
        return "eclipse", min(matched, key=lambda e: abs(e.dt_d) / e.tolerance_d)
    if within:
        return "depth_mismatch", min(within, key=lambda e: abs(e.dt_d) / e.tolerance_d)
    return "no_match", min(eclipses, key=lambda e: abs(e.dt_d))


def _eb_metrics(eb_rows: pd.DataFrame, state: str, eclipse: _Eclipse | None) -> dict[str, Any]:
    row = 0 if eclipse is None else eclipse.row
    metrics: dict[str, Any] = {
        "eb_period_d": _floats(eb_rows, "period_d")[row],
        "eb_epoch_btjd": _floats(eb_rows, "epoch_btjd")[row],
        "eb_morphology": _floats(eb_rows, "morphology")[row],
        "eb_match": state,
    }
    if eclipse is not None:
        metrics["eb_nearest_eclipse"] = eclipse.kind
        metrics["eb_nearest_dt_d"] = eclipse.dt_d
        metrics["eb_tolerance_d"] = eclipse.tolerance_d
        metrics["eb_depth_ratio"] = eclipse.depth_ratio
    return metrics


def _eb_note(state: str, eclipse: _Eclipse | None) -> str:
    prefix = "star is catalogued as an eclipsing binary"
    if state == "no_ephemeris" or eclipse is None:
        return f"{prefix} but its ephemeris is unusable"
    if state == "depth_mismatch":
        return (
            f"{prefix}; the event coincides with its {eclipse.kind} eclipse but the depth ratio "
            f"{eclipse.depth_ratio:.2f} is outside "
            f"{1.0 / EB_DEPTH_RATIO_MAX:.2f}-{EB_DEPTH_RATIO_MAX:.2f}"
        )
    return (
        f"{prefix} but the event does not match its ephemeris "
        f"(nearest {eclipse.kind} eclipse {eclipse.dt_d:+.3f} d away)"
    )


def _simbad_eb(frame: pd.DataFrame) -> pd.Series | None:
    if frame.empty or "otype" not in frame.columns:
        return None
    flagged = np.array([otype.startswith(EB_OTYPE_PREFIXES) for otype in _texts(frame, "otype")])
    positions = np.flatnonzero(flagged)
    return frame.iloc[int(positions[0])] if positions.size else None


def known_object(
    ctx: VetContext, known: KnownSources, simbad: SimbadClient | None = None
) -> VettingResult:
    name = "known_object"
    event = ctx.event
    tic_id = int(event.tic_id)
    tolerance = _match_tolerance_d(ctx)
    span = _span(ctx.lc)
    thresholds: dict[str, Any] = {
        "match_tolerance_d": tolerance,
        "simbad_radius_arcsec": SIMBAD_RADIUS_ARCSEC,
        "eb_depth_ratio_max": EB_DEPTH_RATIO_MAX,
        "shape_ratio_max": SHAPE_RATIO_MAX,
    }
    tables = {
        "toi": known.toi_for(tic_id),
        "ctoi": known.ctoi_for(tic_id),
        "nea": known.nea_for(tic_id),
        "tce": known.tces_for(tic_id),
    }
    eb_rows = known.eb_for(tic_id)
    metrics: dict[str, Any] = {f"n_{key}": len(rows) for key, rows in tables.items()}
    metrics["n_eb"] = len(eb_rows)

    hits: list[_Hit] = []
    host_ids: list[str] = []
    planets: list[_Planet] = []
    closest: float | None = None
    for catalogue in CATALOGUE_ORDER:
        rows = tables[catalogue]
        if rows.empty:
            continue
        hit, nearest, labels = _scan(catalogue, rows, event.t0, tolerance, span)
        if catalogue != "tce":
            host_ids.extend(labels)
        if catalogue in HOST_CATALOGUES:
            planets.extend(_planets(catalogue, rows, event.t0))
        if hit is not None:
            hits.append(hit)
        if nearest is not None and (closest is None or nearest < closest):
            closest = nearest

    eb_source = ""
    eb_state = ""
    eclipse: _Eclipse | None = None
    simbad_error = ""
    metrics["simbad_checked"] = False
    if len(eb_rows):
        eb_source = "tess_eb"
        eb_state, eclipse = _assess_eb(ctx, eb_rows, tolerance)
        metrics.update(_eb_metrics(eb_rows, eb_state, eclipse))
    elif simbad is not None:
        position = _position(ctx.target)
        if position is None:
            simbad_error = "target position unknown"
        else:
            try:
                frame = simbad.cone(position[0], position[1], SIMBAD_RADIUS_ARCSEC)
            except SERVICE_ERRORS as exc:
                simbad_error = f"{type(exc).__name__}: {exc}"
                _service_failed("simbad", event.event_id, simbad_error)
            else:
                metrics["simbad_checked"] = True
                metrics["simbad_n_objects"] = len(frame)
                eb_object = _simbad_eb(frame)
                shown = eb_object
                if shown is None and len(frame):
                    shown = frame.iloc[0]
                if shown is not None:
                    metrics["simbad_main_id"] = str(shown.get("main_id", ""))
                    metrics["simbad_otype"] = str(shown.get("otype", ""))
                    metrics["simbad_sep_arcsec"] = shown.get("sep_arcsec")
                if eb_object is not None:
                    eb_source = "simbad"
    if simbad_error:
        metrics["simbad_error"] = simbad_error

    if closest is not None:
        metrics["closest_dt_d"] = closest
    if host_ids:
        metrics["host_ids"] = _joined(host_ids)

    primary = hits[0] if hits else None
    if primary is not None:
        metrics.update(
            {
                "catalogue": primary.catalogue,
                "catalogue_id": primary.ident,
                "catalogue_epoch_btjd": primary.epoch_btjd,
                "catalogue_period_d": primary.period_d,
                "matched_epoch_btjd": primary.predicted_btjd,
                "dt_d": primary.dt_d,
                "n_matched": len(hits),
                "matched_catalogues": ",".join(hit.catalogue for hit in hits),
                "matched_ids": _joined([hit.ident for hit in hits]),
            }
        )
    confirmed = next((hit for hit in hits if hit.confirmed), None)
    shape = None
    if primary is None:
        shape = _shape_match(planets, event.depth_ppm, event.duration_h)
    override = confirmed.catalogue if confirmed is not None else None
    if override is None and shape is not None and shape.confirmed:
        override = shape.catalogue
    if eb_source:
        metrics["eb_source"] = eb_source
    overridden = False
    if eb_source == "simbad" or eb_state == "eclipse":
        if override is None:
            return _result(ctx, name, "fail", metrics, thresholds, "catalogued eclipsing binary")
        metrics["eb_overridden_by"] = override
        overridden = True
    false_positive = next((hit for hit in hits if hit.false_positive), None)
    if false_positive is not None and confirmed is None:
        metrics["catalogue_disposition"] = false_positive.disposition
        note = (
            f"known false positive: {false_positive.ident} "
            f"(TFOPWG disposition {false_positive.disposition})"
        )
        return _result(ctx, name, "fail", metrics, thresholds, note)
    if primary is not None:
        note = (
            f"event matches {primary.ident} ({primary.catalogue}) at BTJD "
            f"{primary.predicted_btjd:.3f}, dt {primary.dt_d:+.3f} d"
        )
        if overridden:
            note += "; a confirmed-planet match overrides the eclipsing-binary flag"
        elif eb_source:
            note += "; the host is also catalogued as an eclipsing binary but the event is not at an eclipse"
        return _result(ctx, name, "known", metrics, thresholds, note)
    if shape is not None:
        metrics.update(
            {
                "catalogue": shape.catalogue,
                "catalogue_id": shape.ident,
                "catalogue_depth_ppm": shape.depth_ppm,
                "catalogue_duration_h": shape.duration_h,
                "depth_ratio": event.depth_ppm / shape.depth_ppm,
                "duration_ratio": event.duration_h / shape.duration_h,
                "dt_d": shape.dt_d,
                "shape_match": True,
            }
        )
        note = _shape_note(shape)
        if overridden:
            note += "; a confirmed-planet match overrides the eclipsing-binary flag"
        elif eb_source:
            note += "; the host is also catalogued as an eclipsing binary but the event is not at an eclipse"
        return _result(ctx, name, "known", metrics, thresholds, note)
    if eb_source:
        return _result(ctx, name, "uncertain", metrics, thresholds, _eb_note(eb_state, eclipse))
    if simbad_error:
        note = f"SIMBAD unavailable: {simbad_error}"
        return _result(ctx, name, "not_run", metrics, thresholds, note)
    if planets:
        names = [planet.ident for planet in planets]
        metrics["n_host_planets"] = len(planets)
        metrics["host_planet_ids"] = _joined(names)
        note = f"the star hosts {_joined(names)}; this event matches none of its known transits"
        return _result(ctx, name, "uncertain", metrics, thresholds, note)
    if host_ids:
        offset = f", closest transit {closest:.3f} d away" if closest is not None else ""
        note = f"host of {_joined(host_ids)}; event does not match a catalogued transit{offset}"
        return _result(ctx, name, "pass", metrics, thresholds, note)
    return _result(ctx, name, "pass", metrics, thresholds, "no catalogued object at this time")


def _separations(frame: pd.DataFrame) -> np.ndarray:
    if "sep_j2000_arcsec" in frame.columns:
        return _floats(frame, "sep_j2000_arcsec")
    return _floats(frame, "sep_arcsec")


def _find_target(frame: pd.DataFrame, source_id: int | None) -> int | None:
    if source_id is not None and "source_id" in frame.columns:
        matches = np.flatnonzero(frame["source_id"].to_numpy() == source_id)
        if matches.size:
            return int(matches[0])
    sep = _separations(frame)
    if not np.isfinite(sep).any():
        return None
    index = int(np.nanargmin(sep))
    return index if sep[index] <= TARGET_MATCH_ARCSEC else None


def _psf_required_depths(
    sep_arcsec: np.ndarray, delta_tmag: np.ndarray, depth: float, pixel_arcsec: float
) -> np.ndarray:
    in_aperture = ncx2.cdf(
        (PSF_APERTURE_RADIUS_PX / PSF_SIGMA_PX) ** 2,
        df=2,
        nc=(sep_arcsec / pixel_arcsec / PSF_SIGMA_PX) ** 2,
    )
    flux_ratio = 10.0 ** (-0.4 * delta_tmag)
    with np.errstate(divide="ignore", invalid="ignore"):
        required = depth * TARGET_APERTURE_FRACTION / (in_aperture * flux_ratio)
    return np.asarray(required, dtype=np.float64)


def neighbours(ctx: VetContext, gaia: GaiaClient) -> VettingResult:
    name = "neighbours"
    cfg = ctx.cfg.vetting.neighbours
    radius = cfg.radius_px * cfg.pixel_arcsec
    thresholds: dict[str, Any] = {
        "radius_arcsec": radius,
        "radius_px": cfg.radius_px,
        "pixel_arcsec": cfg.pixel_arcsec,
        "max_delta_tmag": cfg.max_delta_tmag,
        "pm_margin_arcsec": PM_MARGIN_ARCSEC,
    }
    position = _position(ctx.target)
    if position is None:
        return _result(ctx, name, "not_run", {}, thresholds, "target position unknown")
    depth = ctx.event.depth_ppm / PPM
    if not (math.isfinite(depth) and depth > 0.0):
        return _result(ctx, name, "not_run", {}, thresholds, "event depth is not positive")
    try:
        frame = gaia.cone(position[0], position[1], radius + PM_MARGIN_ARCSEC)
    except SERVICE_ERRORS as exc:
        reason = f"{type(exc).__name__}: {exc}"
        _service_failed("gaia", ctx.event.event_id, reason)
        return _result(ctx, name, "not_run", {}, thresholds, f"Gaia query failed: {reason}")
    if frame.empty:
        return _result(ctx, name, "not_run", {}, thresholds, "no Gaia sources in the cone")
    target_index = _find_target(frame, ctx.target.gaia_source_id)
    if target_index is None:
        note = "target not identified in the Gaia cone"
        return _result(ctx, name, "not_run", {"n_sources": len(frame)}, thresholds, note)

    tmag = _floats(frame, "tmag")
    sep = _separations(frame)
    in_eb = _bools(frame, "in_vari_eb")
    source_ids = frame["source_id"].to_numpy() if "source_id" in frame.columns else None
    target_tmag = float(tmag[target_index])
    if ctx.target.tmag is not None and math.isfinite(ctx.target.tmag):
        target_tmag = float(ctx.target.tmag)
    if not math.isfinite(target_tmag):
        return _result(ctx, name, "not_run", {}, thresholds, "target Tmag unknown")

    candidates_mask = sep <= radius
    candidates_mask[target_index] = False
    has_mag = np.isfinite(tmag)
    delta = tmag - target_tmag
    keep = candidates_mask & has_mag & (delta <= cfg.max_delta_tmag)
    ratios = np.where(keep, 10.0 ** (-0.4 * np.where(has_mag, delta, 0.0)), 0.0)
    total = float(ratios.sum())
    target_share = 1.0 / (1.0 + total)
    shares = ratios / (1.0 + total)
    n_neighbours = int(keep.sum())

    metrics: dict[str, Any] = {
        "depth_frac": depth,
        "target_tmag": target_tmag,
        "target_flux_share": target_share,
        "n_sources": len(frame),
        "n_neighbours": n_neighbours,
        "n_no_tmag": int((candidates_mask & ~has_mag).sum()),
        "target_in_vari_eb": bool(in_eb[target_index]),
        "target_sep_arcsec": sep[target_index],
        "max_neighbour_flux_share": float(shares.max()) if n_neighbours else 0.0,
    }
    if "sep_arcsec" in frame.columns:
        metrics["target_sep_gaia_epoch_arcsec"] = _floats(frame, "sep_arcsec")[target_index]
    if source_ids is not None:
        metrics["target_source_id"] = int(source_ids[target_index])
    if "ruwe" in frame.columns:
        metrics["target_ruwe"] = _floats(frame, "ruwe")[target_index]
    if n_neighbours:
        metrics["brightest_neighbour_delta_tmag"] = float(delta[keep].min())
        metrics["nearest_neighbour_sep_arcsec"] = float(sep[keep].min())
        required = _psf_required_depths(sep[keep], delta[keep], depth, cfg.pixel_arcsec)
        limiting = int(np.argmin(required))
        metrics["psf_min_required_depth"] = float(required[limiting])
        metrics["psf_limiting_sep_arcsec"] = float(sep[keep][limiting])
        metrics["psf_limiting_delta_tmag"] = float(delta[keep][limiting])
    else:
        metrics["psf_min_required_depth"] = PSF_NO_NEIGHBOUR_DEPTH

    if depth > target_share:
        note = (
            f"event depth {depth * 100:.2f}% exceeds the target flux share "
            f"{target_share * 100:.2f}%; the target cannot host it"
        )
        return _result(ctx, name, "fail", metrics, thresholds, note)

    able = keep & (shares >= depth)
    n_able = int(able.sum())
    metrics["n_candidates"] = n_able
    if n_able:
        order = np.flatnonzero(able)[np.argsort(sep[able], kind="stable")]
        metrics["candidate_brightest_delta_tmag"] = float(delta[able].min())
        metrics["candidate_nearest_sep_arcsec"] = float(sep[able].min())
        if source_ids is not None:
            metrics["candidate_source_ids"] = _joined([str(int(source_ids[i])) for i in order])
        note = (
            f"{n_able} neighbour(s) could produce the depth; brightest dTmag "
            f"{metrics['candidate_brightest_delta_tmag']:.2f}, nearest "
            f"{metrics['candidate_nearest_sep_arcsec']:.1f} arcsec"
        )
        return _result(ctx, name, "uncertain", metrics, thresholds, note)
    if n_neighbours:
        note = f"{n_neighbours} neighbour(s) within {radius:.0f} arcsec; none can produce the depth"
    else:
        note = f"no neighbours within {radius:.0f} arcsec and {cfg.max_delta_tmag:g} mag"
    return _result(ctx, name, "pass", metrics, thresholds, note)


def _segment_closest(x0: float, y0: float, x1: float, y1: float) -> tuple[float, float]:
    dx = x1 - x0
    dy = y1 - y0
    length2 = dx * dx + dy * dy
    if length2 <= 0.0:
        return math.hypot(x0, y0), 0.0
    s = min(1.0, max(0.0, -(x0 * dx + y0 * dy) / length2))
    return math.hypot(x0 + s * dx, y0 + s * dy), s


def _all_finite(*values: float) -> bool:
    return all(math.isfinite(v) for v in values)


def _clip_fractions(ta: float, tb: float, lo_h: float, hi_h: float) -> tuple[float, float] | None:
    if tb - ta <= TIME_EPS_H:
        return (0.0, 1.0) if lo_h - TIME_EPS_H <= ta <= hi_h + TIME_EPS_H else None
    start = max(0.0, (lo_h - ta) / (tb - ta))
    stop = min(1.0, (hi_h - ta) / (tb - ta))
    return (start, stop) if stop >= start else None


def _closest_approach(
    detections: list[_Detection], lo_h: float, hi_h: float, step_h: float
) -> tuple[float, float]:
    ordered = sorted(detections, key=lambda d: d.index)
    best = (math.inf, math.nan)
    for d in ordered:
        if lo_h - TIME_EPS_H <= d.hours <= hi_h + TIME_EPS_H and d.dist < best[0]:
            best = (d.dist, d.hours)
        if not _all_finite(d.x, d.y, d.vx, d.vy):
            continue
        start = max(lo_h, d.hours - 0.5 * step_h)
        stop = min(hi_h, d.hours + 0.5 * step_h)
        if stop < start:
            continue
        dist, frac = _segment_closest(
            d.x + d.vx * (start - d.hours),
            d.y + d.vy * (start - d.hours),
            d.x + d.vx * (stop - d.hours),
            d.y + d.vy * (stop - d.hours),
        )
        if dist < best[0]:
            best = (dist, start + frac * (stop - start))
    for a, b in pairwise(ordered):
        if b.index != a.index + 1 or not _all_finite(a.x, a.y, b.x, b.y):
            continue
        fractions = _clip_fractions(a.hours, b.hours, lo_h, hi_h)
        if fractions is None:
            continue
        start, stop = fractions
        dist, frac = _segment_closest(
            a.x + start * (b.x - a.x),
            a.y + start * (b.y - a.y),
            a.x + stop * (b.x - a.x),
            a.y + stop * (b.y - a.y),
        )
        if dist < best[0]:
            best = (dist, a.hours + (start + frac * (stop - start)) * (b.hours - a.hours))
    return best


def _tangent_offsets(
    ra: np.ndarray, dec: np.ndarray, ra0: float, dec0: float
) -> tuple[np.ndarray, np.ndarray]:
    d_ra = (ra - ra0 + 180.0) % 360.0 - 180.0
    x = d_ra * math.cos(math.radians(dec0)) * ARCSEC_PER_DEG
    y = (dec - dec0) * ARCSEC_PER_DEG
    return x, y


def _body_key(number: float, name: str) -> str:
    if math.isfinite(number):
        return f"#{int(number)}"
    return name or "unknown"


def _body_label(number: float, name: str) -> str:
    if math.isfinite(number):
        return f"{int(number)} {name}".strip()
    return name or "unknown"


def _asteroid_epochs(duration_h: float, minimum: int) -> tuple[np.ndarray, float]:
    window_h = duration_h + 2.0 * BACKGROUND_MARGIN_H
    count = max(minimum, min(MAX_ASTEROID_EPOCHS, math.ceil(window_h)))
    half = 0.5 * window_h
    if count > 1:
        return np.linspace(-half, half, count), window_h / (count - 1)
    return np.zeros(1), window_h


def _bright_for_background(vmag: float) -> bool:
    return not vmag > BACKGROUND_VMAG_MAX


def _when(hours: float) -> str:
    if abs(hours) < 0.05:
        return "at mid-event"
    side = "before" if hours < 0.0 else "after"
    return f"{abs(hours):.1f} h {side} mid-event"


def asteroid(ctx: VetContext, skybot: SkybotClient | LocalAsteroidClient) -> VettingResult:
    test = "asteroid"
    cfg = ctx.cfg.vetting.asteroid
    cross = ctx.cfg.vetting.neighbours.pixel_arcsec * cfg.cross_px
    thresholds: dict[str, Any] = {
        "cross_arcsec": cross,
        "cross_px": cfg.cross_px,
        "radius_arcsec": cfg.radius_arcsec,
        "vmag_limit": cfg.vmag_limit,
        "n_epochs": cfg.n_epochs,
        "background_reach_arcsec": BACKGROUND_REACH_ARCSEC,
        "background_vmag_max": BACKGROUND_VMAG_MAX,
        "background_margin_h": BACKGROUND_MARGIN_H,
        "max_epochs": MAX_ASTEROID_EPOCHS,
    }
    position = _position(ctx.target)
    if position is None:
        return _result(ctx, test, "not_run", {}, thresholds, "target position unknown")
    ra0, dec0 = position
    event = ctx.event
    duration_d = event.duration_h / HOURS_PER_DAY
    if not (math.isfinite(event.t0) and math.isfinite(duration_d) and duration_d > 0.0):
        return _result(ctx, test, "not_run", {}, thresholds, "event time or duration invalid")
    half_window_h = 0.5 * event.duration_h
    half_reach_h = half_window_h + BACKGROUND_MARGIN_H
    radius = cfg.radius_arcsec
    if cfg.single_query:
        # One request at mid-dip. Each body's reported motion carries it across the whole
        # window (step = window), and the cone is widened so that a body moving at up to
        # max_rate_arcsec_h that reaches the star at any time in the window is included.
        offsets_h = np.zeros(1)
        step_h = 2.0 * half_reach_h
        radius = cfg.radius_arcsec + cfg.max_rate_arcsec_h * half_reach_h
        thresholds["single_query_radius_arcsec"] = radius
    else:
        offsets_h, step_h = _asteroid_epochs(event.duration_h, cfg.n_epochs)

    tracks: dict[str, list[_Detection]] = {}
    info: dict[str, tuple[str, float, str]] = {}
    n_faint = 0
    n_queried = 0
    n_epoch_failed = 0
    error = ""
    epoch_error = ""
    n_total = len(offsets_h)
    needed = math.ceil(MIN_EPOCH_FRACTION * n_total)
    for index, offset_h in enumerate(offsets_h):
        epoch_jd = float(event.t0 + offset_h / HOURS_PER_DAY + BJD_OFFSET)
        try:
            frame = skybot.conesearch(ra0, dec0, epoch_jd, radius, observer=SKYBOT_OBSERVER)
        except SkybotEpochError as exc:
            n_epoch_failed += 1
            epoch_error = f"epoch outside the SkyBoT span: {exc}"
            if n_epoch_failed > n_total - needed:
                break
            continue
        except SERVICE_ERRORS as exc:
            error = f"{type(exc).__name__}: {exc}"
            _service_failed("skybot", event.event_id, error)
            break
        n_queried += 1
        if frame.empty:
            continue
        numbers = _floats(frame, "number")
        names = _texts(frame, "name")
        classes = _texts(frame, "class_name")
        vmags = _floats(frame, "v_mag")
        dists = _floats(frame, "dist_arcsec")
        x, y = _tangent_offsets(_floats(frame, "ra"), _floats(frame, "dec"), ra0, dec0)
        vx = _floats(frame, "d_ra_arcsec_h")
        vy = _floats(frame, "d_dec_arcsec_h")
        shift_h = np.nan_to_num(_floats(frame, "epoch_offset_d"), nan=0.0) * HOURS_PER_DAY
        for row in range(len(frame)):
            vmag = float(vmags[row])
            if math.isfinite(vmag) and vmag > cfg.vmag_limit:
                n_faint += 1
                continue
            dist = float(dists[row])
            if not math.isfinite(dist):
                dist = math.hypot(float(x[row]), float(y[row]))
            if not math.isfinite(dist):
                continue
            key = _body_key(float(numbers[row]), names[row])
            info.setdefault(key, (_body_label(float(numbers[row]), names[row]), vmag, classes[row]))
            tracks.setdefault(key, []).append(
                _Detection(
                    index=index,
                    hours=float(offset_h + shift_h[row]),
                    x=float(x[row]),
                    y=float(y[row]),
                    vx=float(vx[row]),
                    vy=float(vy[row]),
                    dist=dist,
                )
            )

    bodies: list[_Body] = []
    for key, dets in tracks.items():
        approach, _ = _closest_approach(dets, -half_window_h, half_window_h, step_h)
        reach, reach_hours = _closest_approach(dets, -half_reach_h, half_reach_h, step_h)
        bodies.append(_Body(key, *info[key], approach, reach, reach_hours))
    bodies.sort(key=lambda body: (body.approach, body.key))
    background = sorted(
        (
            body
            for body in bodies
            if _bright_for_background(body.vmag) and body.reach <= BACKGROUND_REACH_ARCSEC
        ),
        key=lambda body: (body.reach, body.key),
    )
    metrics: dict[str, Any] = {
        "n_epochs_queried": n_queried,
        "n_bodies": len(bodies),
        "n_faint_ignored": n_faint,
        "n_background_bodies": len(background),
    }
    if bodies:
        nearest = bodies[0]
        metrics.update(
            {
                "nearest_approach_arcsec": nearest.approach,
                "nearest_body": nearest.label,
                "nearest_body_vmag": nearest.vmag,
                "nearest_body_class": nearest.class_name,
            }
        )
    if background:
        closest = background[0]
        metrics.update(
            {
                "nearest_background_body": closest.label,
                "nearest_background_vmag": closest.vmag,
                "nearest_background_sep_arcsec": closest.reach,
                "nearest_background_btjd": event.t0 + closest.reach_hours / HOURS_PER_DAY,
                "nearest_background_hours_from_t0": closest.reach_hours,
            }
        )
    crossing = [body for body in bodies if body.approach <= cross]
    if error:
        metrics["error"] = error
    if n_epoch_failed:
        metrics["epoch_error"] = epoch_error
        metrics["n_epochs_failed"] = n_epoch_failed
    if crossing:
        metrics["n_crossing"] = len(crossing)
        note = (
            f"solar-system body {crossing[0].label} passes within "
            f"{crossing[0].approach:.1f} arcsec of the target during the event "
            f"(limit {cross:.1f} arcsec)"
        )
        return _result(ctx, test, "fail", metrics, thresholds, note)
    if error:
        return _result(ctx, test, "not_run", metrics, thresholds, f"SkyBoT unavailable: {error}")
    if n_epoch_failed and n_queried < needed:
        return _result(
            ctx, test, "not_run", metrics, thresholds, f"SkyBoT unavailable: {epoch_error}"
        )
    unavailable = (
        f"; {n_epoch_failed} of {n_total} SkyBoT epochs were unavailable" if n_epoch_failed else ""
    )
    if background:
        closest = background[0]
        vmag_text = f"V {closest.vmag:.1f}" if math.isfinite(closest.vmag) else "V unknown"
        note = (
            f"bright solar-system body {closest.label} ({vmag_text}) came within "
            f"{closest.reach:.0f} arcsec of the target at BTJD "
            f"{event.t0 + closest.reach_hours / HOURS_PER_DAY:.3f} "
            f"({_when(closest.reach_hours)}), inside the {BACKGROUND_REACH_ARCSEC:.0f} arcsec "
            f"reach of the background pixels, so it may have disturbed the background estimate"
        )
        if len(background) > 1:
            note += f"; {len(background)} such bodies in all"
        return _result(ctx, test, "uncertain", metrics, thresholds, note + unavailable)
    if bodies:
        approach = min(body.approach for body in bodies)
        shown = f"{approach:.1f} arcsec" if math.isfinite(approach) else "not in the event window"
        note = (
            f"{len(bodies)} body(ies) in the cone, closest approach {shown} "
            f"(limit {cross:.1f} arcsec)"
        )
    else:
        note = "no bright solar-system bodies in the cone"
    return _result(ctx, test, "pass", metrics, thresholds, note + unavailable)


def _not_run(ctx: VetContext, test: str, note: str, metrics: dict[str, Any]) -> VettingResult:
    return _result(ctx, test, "not_run", metrics, {}, note)


def _guarded(ctx: VetContext, test: str, run: Callable[[], VettingResult]) -> VettingResult:
    try:
        return run()
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        log.warning("tier1.test_failed", test=test, event_id=ctx.event.event_id, error=reason)
        return _not_run(ctx, test, reason, {})


def run_tier1(ctx: VetContext, services: Tier1Services) -> list[VettingResult]:
    results = [
        _guarded(ctx, "known_object", partial(known_object, ctx, services.known, services.simbad))
    ]
    if services.gaia is None:
        results.append(_not_run(ctx, "neighbours", UNAVAILABLE_NOTE, {"missing_client": "gaia"}))
    else:
        results.append(_guarded(ctx, "neighbours", partial(neighbours, ctx, services.gaia)))
    if services.skybot is None:
        results.append(_not_run(ctx, "asteroid", UNAVAILABLE_NOTE, {"missing_client": "skybot"}))
    else:
        results.append(_guarded(ctx, "asteroid", partial(asteroid, ctx, services.skybot)))
    return results
