from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

import numpy as np
from wotan import flatten as wotan_flatten

from solo.config import SoloConfig
from solo.logging import get_logger
from solo.models import EventRecord, Interval
from solo.models.vetting import MetricValue, VettingResult, VettingStatus
from solo.stages.s3_search.shapes import fit_shapes
from solo.stages.s3_search.templates import Template, template_from_event
from solo.stages.s4_vetting.context import VetContext

log = get_logger(__name__)

__all__ = [
    "TEST_DEPTH_RADIUS",
    "TEST_FLARE_ARTIFACT",
    "TEST_SECONDARY",
    "TEST_SECTOR_COINCIDENCE",
    "TEST_SHAPE",
    "TEST_SYSTEMATICS_WINDOW",
    "depth_radius",
    "flare_artifact",
    "run_tier0",
    "secondary",
    "sector_coincidence",
    "shape",
    "systematics_window",
    "systematics_window_h",
]

TIER = 0

TEST_SYSTEMATICS_WINDOW = "systematics_window"
TEST_SHAPE = "shape"
TEST_DEPTH_RADIUS = "depth_radius"
TEST_FLARE_ARTIFACT = "flare_artifact"
TEST_SECONDARY = "secondary"
TEST_SECTOR_COINCIDENCE = "sector_coincidence"

HOURS_PER_DAY = 24.0
PPM = 1.0e6

R_SUN_NOMINAL_M = 6.957e8
R_JUP_NOMINAL_M = 7.1492e7
RJUP_PER_RSUN = R_SUN_NOMINAL_M / R_JUP_NOMINAL_M

LONG_EVENT_REF_H = 4.0

MIN_GROUP_EVENTS = 20
MIN_RATE_FLOOR = 0.5
UNKNOWN_CAMERA_CCD = (-1, -1)

_MIN_LOCAL_POINTS = 30
_MIN_DIP_POINTS = 3

_SHAPE_KEY = "dbic_u_v"

_KIND_LABELS = {
    "dump": "momentum dump",
    "gap": "data gap",
    "orbit_edge": "orbit edge",
    "straylight": "stray-light interval",
}

Metrics = dict[str, MetricValue]


def _num(x: float | None) -> float | None:
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def _finite(values: Mapping[str, float], key: str) -> float | None:
    v = values.get(key)
    if v is None:
        return None
    return _num(v)


def _result(
    event: EventRecord,
    test: str,
    status: VettingStatus,
    *,
    metrics: Metrics | None = None,
    thresholds: Metrics | None = None,
    note: str = "",
) -> VettingResult:
    return VettingResult(
        event_id=event.event_id,
        tic_id=event.tic_id,
        sector=event.sector,
        tier=TIER,
        test=test,
        status=status,
        metrics=metrics or {},
        thresholds=thresholds or {},
        note=note,
    )


def _not_run(
    event: EventRecord, test: str, note: str, thresholds: Metrics | None = None
) -> VettingResult:
    return _result(event, test, "not_run", thresholds=thresholds, note=note)


def _event_timing_ok(event: EventRecord) -> bool:
    return math.isfinite(event.t0) and math.isfinite(event.duration_h) and event.duration_h > 0.0


def _usable_shape(shape: Mapping[str, float]) -> bool:
    return bool(shape) and "failed" not in shape


def _level1(ctx: VetContext) -> dict[str, float] | None:
    stored = ctx.event.level1_shape
    usable_stored = _usable_shape(stored)
    if usable_stored and _SHAPE_KEY in stored:
        return stored
    fallback = stored if usable_stored else None
    try:
        computed = fit_shapes(ctx.lc.time, ctx.det.flux_flat, ctx.det.usable, ctx.event, ctx.cfg)
    except ValueError as exc:
        log.warning("level 1 refit failed", event_id=ctx.event.event_id, error=str(exc))
        return fallback
    return computed if _usable_shape(computed) else fallback


def _template(event: EventRecord, cfg: SoloConfig) -> Template | None:
    try:
        return template_from_event(event, cfg)
    except ValueError:
        return None


def _dip_bounds(event: EventRecord, tpl: Template | None) -> tuple[float, float]:
    if tpl is not None:
        lo, hi = tpl.support_d
    else:
        half = 0.5 * max(event.duration_h, 0.0) / HOURS_PER_DAY
        lo, hi = -half, half
    return event.t0 + lo, event.t0 + hi


def _span_distance_d(start: float, end: float, lo: float, hi: float) -> float:
    return max(0.0, lo - end, start - hi)


def _nearest_interval_h(start: float, end: float, intervals: Sequence[Interval]) -> float | None:
    if not intervals:
        return None
    return HOURS_PER_DAY * min(_span_distance_d(start, end, iv.start, iv.end) for iv in intervals)


def _nearest_edge_h(start: float, end: float, segments: Sequence[Interval]) -> float | None:
    if not segments:
        return None
    edges = [e for seg in segments for e in (seg.start, seg.end)]
    return HOURS_PER_DAY * min(_span_distance_d(start, end, e, e) for e in edges)


def systematics_window_h(duration_h: float, cfg: SoloConfig) -> float:
    s = cfg.vetting.systematics
    return s.window_h * s.band_factor * max(1.0, duration_h / LONG_EVENT_REF_H)


def systematics_window(ctx: VetContext) -> VettingResult:
    event, lc, cfg = ctx.event, ctx.lc, ctx.cfg
    s = cfg.vetting.systematics
    thresholds: Metrics = {
        "window_h": s.window_h,
        "band_factor": s.band_factor,
        "long_event_ref_h": LONG_EVENT_REF_H,
        "ramp_bic_margin": s.ramp_bic_margin,
    }
    if lc.time.size == 0:
        return _not_run(event, TEST_SYSTEMATICS_WINDOW, "empty light curve", thresholds)
    if not _event_timing_ok(event):
        return _not_run(
            event, TEST_SYSTEMATICS_WINDOW, "event time or duration invalid", thresholds
        )
    start, end = _dip_bounds(event, _template(event, cfg))
    window_h = systematics_window_h(event.duration_h, cfg)
    distances: dict[str, float | None] = {
        "dump": _nearest_interval_h(start, end, lc.dumps),
        "gap": _nearest_interval_h(start, end, lc.gaps),
        "orbit_edge": _nearest_edge_h(start, end, lc.segments),
        "straylight": _nearest_interval_h(start, end, lc.straylight),
    }
    present = {k: v for k, v in distances.items() if v is not None}
    nearest_kind: str | None = None
    min_dist: float | None = None
    if present:
        nearest_kind, min_dist = min(present.items(), key=lambda kv: kv[1])
    in_window = min_dist is not None and min_dist <= window_h
    metrics: Metrics = {f"{k}_dist_h": v for k, v in distances.items()}
    metrics.update(
        {
            "nearest_kind": nearest_kind,
            "min_dist_h": min_dist,
            "window_h": window_h,
            "in_window": in_window,
        }
    )
    if not in_window or nearest_kind is None or min_dist is None:
        return _result(
            event,
            TEST_SYSTEMATICS_WINDOW,
            "pass",
            metrics=metrics,
            thresholds=thresholds,
            note=f"no dump, gap, orbit edge or stray-light interval within {window_h:.1f} h",
        )
    label = _KIND_LABELS[nearest_kind]
    l1 = _level1(ctx)
    dbic_step = _finite(l1, "dbic_step_trap") if l1 else None
    dbic_ramp = _finite(l1, "dbic_ramp_trap") if l1 else None
    dbic_edge = _finite(l1, "dbic_edge_ramp_trap") if l1 else None
    metrics["dbic_step_trap"] = dbic_step
    metrics["dbic_ramp_trap"] = dbic_ramp
    metrics["dbic_edge_ramp_trap"] = dbic_edge
    beating = [
        (value, name)
        for name, value in (("step", dbic_step), ("ramp", dbic_ramp), ("edge ramp", dbic_edge))
        if value is not None and value < -s.ramp_bic_margin
    ]
    metrics["systematic_beats_transit"] = bool(beating)
    where = f"dip is {min_dist:.2f} h from a {label} (window {window_h:.1f} h)"
    if beating:
        value, winner = min(beating)
        return _result(
            event,
            TEST_SYSTEMATICS_WINDOW,
            "fail",
            metrics=metrics,
            thresholds=thresholds,
            note=f"{where}; the {winner} model beats the transit model (dBIC {value:.1f})",
        )
    if l1 is None:
        return _result(
            event,
            TEST_SYSTEMATICS_WINDOW,
            "uncertain",
            metrics=metrics,
            thresholds=thresholds,
            note=f"{where}; level 1 shape fit unavailable, systematic not excluded",
        )
    tested = "step, linear-ramp and edge-ramp" if dbic_edge is not None else "step and linear-ramp"
    return _result(
        event,
        TEST_SYSTEMATICS_WINDOW,
        "uncertain",
        metrics=metrics,
        thresholds=thresholds,
        note=f"{where}; transit model preferred over the {tested} alternatives",
    )


def shape(ctx: VetContext) -> VettingResult:
    event = ctx.event
    sh = ctx.cfg.vetting.shape
    thresholds: Metrics = {
        "delta_bic_fail": sh.delta_bic_fail,
        "delta_bic_uncertain": sh.delta_bic_uncertain,
        "depth_fail_frac": sh.depth_fail_frac,
    }
    level2 = event.level2_evidence
    lnbf_v = None if (not level2 or "failed" in level2) else _finite(level2, "lnbf_transit_v")
    level2_prefers_v = lnbf_v is not None and lnbf_v < 0.0
    l1 = _level1(ctx)
    if l1 is None:
        if level2_prefers_v:
            return _result(
                event,
                TEST_SHAPE,
                "uncertain",
                metrics={"lnbf_transit_v": lnbf_v},
                thresholds=thresholds,
                note="level 1 shape fit unavailable; level 2 evidence prefers the V shape",
            )
        return _not_run(event, TEST_SHAPE, "level 1 shape fit unavailable", thresholds)
    dbic_u_v = _finite(l1, _SHAPE_KEY)
    if dbic_u_v is None:
        return _not_run(event, TEST_SHAPE, f"level 1 shape fit lacks {_SHAPE_KEY}", thresholds)
    depth_ppm = _finite(l1, "trap_depth_ppm")
    if depth_ppm is None:
        depth_ppm = _num(event.depth_ppm)
    metrics: Metrics = {
        "dbic_u_v": dbic_u_v,
        "dbic_v_trap": _finite(l1, "dbic_v_trap"),
        "dbic_gauss_trap": _finite(l1, "dbic_gauss_trap"),
        "trap_ingress_frac": _finite(l1, "trap_ingress_frac"),
        "u_ingress_frac": _finite(l1, "u_ingress_frac"),
        "trap_depth_ppm": depth_ppm,
        "n_points": _finite(l1, "n_points"),
    }
    if lnbf_v is not None:
        metrics["lnbf_transit_v"] = lnbf_v
    v_strong = dbic_u_v > sh.delta_bic_fail
    v_preferred = dbic_u_v > sh.delta_bic_uncertain
    deep = depth_ppm is not None and depth_ppm / PPM > sh.depth_fail_frac
    if v_strong and deep:
        return _result(
            event,
            TEST_SHAPE,
            "fail",
            metrics=metrics,
            thresholds=thresholds,
            note=(
                f"V shape strongly preferred over every flat-bottomed shape (dBIC {dbic_u_v:.1f}) "
                f"for a deep dip ({(depth_ppm or 0.0) / PPM:.1%})"
            ),
        )
    if v_preferred or level2_prefers_v:
        parts = []
        if v_preferred:
            parts.append(f"V shape preferred over flat-bottomed shapes (dBIC {dbic_u_v:.1f})")
        if level2_prefers_v:
            parts.append(f"level 2 evidence prefers V (ln BF {lnbf_v:.1f})")
        return _result(
            event,
            TEST_SHAPE,
            "uncertain",
            metrics=metrics,
            thresholds=thresholds,
            note="; ".join(parts),
        )
    return _result(
        event,
        TEST_SHAPE,
        "pass",
        metrics=metrics,
        thresholds=thresholds,
        note=f"no clear preference for V over flat-bottomed shapes (dBIC flat-bottomed minus V {dbic_u_v:.1f})",
    )


def depth_radius(ctx: VetContext) -> VettingResult:
    event, lc, target = ctx.event, ctx.lc, ctx.target
    dr = ctx.cfg.vetting.depth_radius
    thresholds: Metrics = {"fail_rjup": dr.fail_rjup, "uncertain_rjup": dr.uncertain_rjup}
    radius = _num(target.radius_rsun)
    if radius is None or radius <= 0.0:
        return _result(
            event,
            TEST_DEPTH_RADIUS,
            "uncertain",
            metrics={"radius_rsun": radius, "dilution_state": lc.dilution_state},
            thresholds=thresholds,
            note="stellar radius unknown",
        )
    observed = _num(event.depth_ppm)
    if observed is None:
        return _not_run(event, TEST_DEPTH_RADIUS, "event depth is not finite", thresholds)
    depth = observed / PPM
    contratio = _num(target.contratio)
    corrected = lc.dilution_state == "uncorrected" and contratio is not None and contratio >= 0.0
    if corrected and contratio is not None:
        depth *= 1.0 + contratio
    rp_min = radius * math.sqrt(max(depth, 0.0)) * RJUP_PER_RSUN
    metrics: Metrics = {
        "depth_ppm": observed,
        "depth_corrected_ppm": depth * PPM,
        "dilution_state": lc.dilution_state,
        "contratio": contratio,
        "dilution_corrected": corrected,
        "radius_rsun": radius,
        "rp_min_rjup": rp_min,
    }
    if lc.dilution_state == "uncorrected" and not corrected:
        dilution_note = "; contamination ratio unknown, depth not dilution corrected"
    elif lc.dilution_state == "unknown":
        dilution_note = "; dilution state unknown, depth not dilution corrected"
    else:
        dilution_note = ""
    summary = (
        f"minimum radius {rp_min:.2f} R_Jup for R* {radius:.2f} R_sun "
        f"and depth {depth * PPM:.0f} ppm{dilution_note}"
    )
    status: VettingStatus
    if rp_min > dr.fail_rjup:
        status = "fail"
    elif rp_min > dr.uncertain_rjup:
        status = "uncertain"
    else:
        status = "pass"
    return _result(
        event, TEST_DEPTH_RADIUS, status, metrics=metrics, thresholds=thresholds, note=summary
    )


def _band_window_d(ctx: VetContext) -> float:
    w = ctx.det.params.get("window_d")
    if isinstance(w, (int, float)) and not isinstance(w, bool) and w > 0.0:
        return float(w)
    band = ctx.det.scale_band_h
    det_cfg = ctx.cfg.detrend
    if band is not None:
        for b, window_d in zip(det_cfg.scale_bands_h, det_cfg.scale_windows_d, strict=True):
            if tuple(b) == tuple(band):
                return float(window_d)
    return float(det_cfg.biweight.window_d)


def _restored_depth_ppm(ctx: VetContext, tpl: Template | None) -> tuple[float, int] | None:
    lc, event = ctx.lc, ctx.event
    window_d = _band_window_d(ctx)
    start, end = _dip_bounds(event, tpl)
    lo_t, hi_t = start - window_d, end + window_d
    i0, i1 = np.searchsorted(lc.time, [lo_t, hi_t])
    t = lc.time[i0:i1]
    flux = lc.flux[i0:i1]
    err = lc.flux_err[i0:i1]
    quality = lc.quality[i0:i1]
    use = lc.usable[i0:i1].copy()
    good = (
        np.isfinite(flux)
        & np.isfinite(err)
        & (err > 0.0)
        & ((quality & lc.quality_bitmask_applied) == 0)
    )
    clipped = np.zeros(t.size, dtype=bool)
    for iv in lc.clipped:
        if iv.end < lo_t or iv.start > hi_t:
            continue
        clipped |= (t >= iv.start) & (t <= iv.end)
    use |= clipped & good
    if int(use.sum()) < _MIN_LOCAL_POINTS:
        return None
    tt, ff = t[use], flux[use]
    bw = ctx.cfg.detrend.biweight
    _, trend = wotan_flatten(
        tt,
        ff,
        method="biweight",
        window_length=window_d,
        edge_cutoff=bw.edge_cutoff_d,
        break_tolerance=bw.break_tolerance_d,
        cval=bw.cval,
        return_trend=True,
    )
    trend = np.asarray(trend, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = 1.0 - ff / trend
    if tpl is not None:
        profile = tpl.profile(tt - event.t0)
    else:
        profile = ((tt >= start) & (tt <= end)).astype(np.float64)
    ok = np.isfinite(y)
    if int(((profile > 0.0) & ok).sum()) < _MIN_DIP_POINTS:
        return None
    p, yy = profile[ok], y[ok]
    denom = float(p @ p)
    if not denom > 0.0:
        return None
    return float(p @ yy) / denom * PPM, int(use.sum())


def flare_artifact(ctx: VetContext) -> VettingResult:
    event, lc, cfg = ctx.event, ctx.lc, ctx.cfg
    fl = cfg.vetting.flare
    thresholds: Metrics = {
        "overlap_durations": fl.overlap_durations,
        "retained_depth_frac": fl.retained_depth_frac,
    }
    if lc.time.size == 0:
        return _not_run(event, TEST_FLARE_ARTIFACT, "empty light curve", thresholds)
    if not _event_timing_ok(event):
        return _not_run(event, TEST_FLARE_ARTIFACT, "event time or duration invalid", thresholds)
    tpl = _template(event, cfg)
    start, end = _dip_bounds(event, tpl)
    reach_d = fl.overlap_durations * max(event.duration_h, 0.0) / HOURS_PER_DAY
    distances = [_span_distance_d(start, end, iv.start, iv.end) for iv in lc.clipped]
    n_near = sum(1 for d in distances if d <= reach_d)
    nearest_h = HOURS_PER_DAY * min(distances) if distances else None
    metrics: Metrics = {
        "n_flares": n_near,
        "nearest_flare_h": nearest_h,
        "n_clipped_intervals": len(distances),
    }
    if n_near == 0:
        return _result(
            event,
            TEST_FLARE_ARTIFACT,
            "pass",
            metrics=metrics,
            thresholds=thresholds,
            note="no clipped flare near the dip",
        )
    estimate = _restored_depth_ppm(ctx, tpl)
    depth = _num(event.depth_ppm)
    if estimate is None or depth is None or depth <= 0.0:
        return _result(
            event,
            TEST_FLARE_ARTIFACT,
            "uncertain",
            metrics=metrics,
            thresholds=thresholds,
            note=f"{n_near} clipped flare(s) near the dip; local depth re-estimate unavailable",
        )
    restored_ppm, n_used = estimate
    retained = restored_ppm / depth
    metrics["depth_restored_ppm"] = restored_ppm
    metrics["retained_depth_frac"] = retained
    metrics["n_restored_cadences"] = n_used
    where = f"{n_near} clipped flare(s) within {reach_d * HOURS_PER_DAY:.1f} h of the dip"
    if retained < fl.retained_depth_frac:
        return _result(
            event,
            TEST_FLARE_ARTIFACT,
            "fail",
            metrics=metrics,
            thresholds=thresholds,
            note=f"{where}; dip keeps only {max(retained, 0.0):.0%} of its depth with the flare restored",
        )
    return _result(
        event,
        TEST_FLARE_ARTIFACT,
        "uncertain",
        metrics=metrics,
        thresholds=thresholds,
        note=f"{where}; dip survives with {retained:.0%} of its depth",
    )


def secondary(ctx: VetContext) -> VettingResult:
    event = ctx.event
    sc = ctx.cfg.vetting.secondary
    thresholds: Metrics = {
        "min_snr": sc.min_snr,
        "depth_frac": sc.depth_frac,
        "duration_ratio_max": sc.duration_ratio_max,
    }
    candidates: list[EventRecord] = []
    n_others = 0
    for other in ctx.star_events:
        if other.event_id == event.event_id:
            continue
        n_others += 1
        if abs(other.t0 - event.t0) * HOURS_PER_DAY <= event.duration_h:
            continue
        if other.snr_emp < sc.min_snr or other.depth_ppm < sc.depth_frac * event.depth_ppm:
            continue
        if not event.duration_h > 0.0:
            continue
        ratio = other.duration_h / event.duration_h
        if not 1.0 / sc.duration_ratio_max <= ratio <= sc.duration_ratio_max:
            continue
        candidates.append(other)
    metrics: Metrics = {"n_other_events": n_others, "n_comparable": len(candidates)}
    if not candidates:
        return _result(
            event,
            TEST_SECONDARY,
            "uncertain",
            metrics=metrics,
            thresholds=thresholds,
            note="no second comparable dip found; the secondary test is weak for a single event",
        )
    best = max(candidates, key=lambda e: (e.snr_emp, e.depth_ppm))
    gap_d = abs(best.t0 - event.t0)
    metrics.update(
        {
            "secondary_event_id": best.event_id,
            "epoch_gap_d": gap_d,
            "secondary_depth_ppm": best.depth_ppm,
            "secondary_duration_h": best.duration_h,
            "secondary_snr_emp": best.snr_emp,
            "depth_ratio": best.depth_ppm / event.depth_ppm if event.depth_ppm > 0.0 else None,
            "duration_ratio": best.duration_h / event.duration_h,
        }
    )
    return _result(
        event,
        TEST_SECONDARY,
        "fail",
        metrics=metrics,
        thresholds=thresholds,
        note=(
            f"second comparable dip {gap_d:.2f} d from the primary (depth "
            f"{best.depth_ppm:.0f} ppm, SNR {best.snr_emp:.1f}); the star shows a second "
            "comparable dip, so it is an eclipsing binary or a periodic planet, not a single transit"
        ),
    )


def _with_level1(ctx: VetContext) -> VetContext:
    try:
        l1 = _level1(ctx)
    except Exception as exc:
        log.warning("level 1 preparation failed", event_id=ctx.event.event_id, error=str(exc))
        return ctx
    if l1 is None or l1 is ctx.event.level1_shape:
        return ctx
    return replace(ctx, event=ctx.event.model_copy(update={"level1_shape": dict(l1)}))


def run_tier0(ctx: VetContext) -> list[VettingResult]:
    prepared = _with_level1(ctx)
    steps: tuple[tuple[str, Callable[[VetContext], VettingResult]], ...] = (
        (TEST_SYSTEMATICS_WINDOW, systematics_window),
        (TEST_SHAPE, shape),
        (TEST_DEPTH_RADIUS, depth_radius),
        (TEST_FLARE_ARTIFACT, flare_artifact),
        (TEST_SECONDARY, secondary),
    )
    results: list[VettingResult] = []
    for name, fn in steps:
        try:
            results.append(fn(prepared))
        except Exception as exc:
            log.warning(
                "tier 0 test raised", event_id=ctx.event.event_id, test=name, error=str(exc)
            )
            results.append(_not_run(ctx.event, name, f"{type(exc).__name__}: {exc}"))
    return results


def _group_key(
    event: EventRecord, camera_ccd: Mapping[int, tuple[int, int]]
) -> tuple[int, int, int]:
    cam_ccd = camera_ccd.get(event.tic_id)
    if cam_ccd is None:
        return (event.sector, *UNKNOWN_CAMERA_CCD)
    return (event.sector, int(cam_ccd[0]), int(cam_ccd[1]))


def _coincidence_group(
    key: tuple[int, int, int], members: list[EventRecord], cfg: SoloConfig
) -> dict[str, VettingResult]:
    cc = cfg.vetting.coincidence
    thresholds: Metrics = {
        "bin_h": cc.bin_h,
        "sigma_fail": cc.sigma_fail,
        "min_count": cc.min_count,
        "min_group_events": MIN_GROUP_EVENTS,
    }
    _, camera, ccd = key
    unknown = (camera, ccd) == UNKNOWN_CAMERA_CCD
    suffix = "; camera and CCD unknown, grouped together" if unknown else ""
    base: Metrics = {"camera": camera, "ccd": ccd, "group_n_events": len(members)}
    out: dict[str, VettingResult] = {}
    if len(members) < MIN_GROUP_EVENTS:
        for ev in members:
            out[ev.event_id] = _result(
                ev,
                TEST_SECTOR_COINCIDENCE,
                "uncertain",
                metrics=dict(base),
                thresholds=thresholds,
                note=(
                    f"only {len(members)} events on camera {camera} CCD {ccd}; "
                    f"rate not estimable below {MIN_GROUP_EVENTS}{suffix}"
                ),
            )
        return out
    bin_d = cc.bin_h / HOURS_PER_DAY
    t0 = np.array([ev.t0 for ev in members], dtype=np.float64)
    bins = np.floor(t0 / bin_d).astype(np.int64)
    first = int(bins.min())
    counts = np.bincount(bins - first)
    occupied_mean = float(counts[counts > 0].mean())
    lam = max(float(np.median(counts)), occupied_mean, MIN_RATE_FLOOR)
    n_event = counts[bins - first]
    z = (n_event - lam) / math.sqrt(lam)
    snrs = np.array([ev.snr_emp for ev in members], dtype=np.float64)
    typical = {
        int(b): float(np.median(snrs[bins == b])) for b in np.unique(bins[n_event >= cc.min_count])
    }
    for ev, n_in_bin, z_i, b in zip(
        members, n_event.tolist(), z.tolist(), bins.tolist(), strict=True
    ):
        metrics: Metrics = dict(base)
        metrics.update(
            {
                "n_bins": int(counts.size),
                "bin_start_btjd": b * bin_d,
                "bin_count": int(n_in_bin),
                "expected_per_bin": lam,
                "z": z_i,
            }
        )
        burst = z_i >= cc.sigma_fail and n_in_bin >= cc.min_count
        median_snr = typical.get(int(b), math.nan)
        stands_out = (
            burst
            and cc.strong_factor > 0.0
            and math.isfinite(median_snr)
            and ev.snr_emp >= cc.strong_factor * median_snr
        )
        metrics["bin_median_snr"] = median_snr if math.isfinite(median_snr) else None
        status: VettingStatus = "pass"
        if stands_out:
            status = "uncertain"
        elif burst:
            status = "fail"
        if stands_out:
            note = (
                f"{n_in_bin} events in one {cc.bin_h:g} h bin on camera {camera} CCD {ccd} "
                f"against {lam:.1f} expected (z {z_i:.1f}), but this one is much stronger than "
                f"the rest (S/N {ev.snr_emp:.0f} against a typical {median_snr:.0f}){suffix}"
            )
        elif burst:
            note = (
                f"{n_in_bin} events in one {cc.bin_h:g} h bin on camera {camera} CCD {ccd} "
                f"against {lam:.1f} expected (z {z_i:.1f}); likely a common systematic{suffix}"
            )
        else:
            note = (
                f"{n_in_bin} events in this {cc.bin_h:g} h bin against {lam:.1f} expected "
                f"(z {z_i:.1f}){suffix}"
            )
        out[ev.event_id] = _result(
            ev,
            TEST_SECTOR_COINCIDENCE,
            status,
            metrics=metrics,
            thresholds=thresholds,
            note=note,
        )
    return out


def sector_coincidence(
    events: Sequence[EventRecord],
    camera_ccd: Mapping[int, tuple[int, int]],
    cfg: SoloConfig,
) -> dict[str, VettingResult]:
    thresholds: Metrics = {
        "bin_h": cfg.vetting.coincidence.bin_h,
        "sigma_fail": cfg.vetting.coincidence.sigma_fail,
        "min_count": cfg.vetting.coincidence.min_count,
        "min_group_events": MIN_GROUP_EVENTS,
    }
    out: dict[str, VettingResult] = {}
    groups: dict[tuple[int, int, int], list[EventRecord]] = {}
    for ev in events:
        if not math.isfinite(ev.t0):
            out[ev.event_id] = _not_run(
                ev, TEST_SECTOR_COINCIDENCE, "event time not finite", thresholds
            )
            continue
        groups.setdefault(_group_key(ev, camera_ccd), []).append(ev)
    for key in sorted(groups):
        out.update(_coincidence_group(key, groups[key], cfg))
    return out
