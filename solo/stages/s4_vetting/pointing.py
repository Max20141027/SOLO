from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from solo.config import DumpJitterVetConfig, SoloConfig
from solo.logging import get_logger
from solo.models import EventRecord
from solo.models.vetting import MetricValue, VettingResult, VettingStatus
from solo.stages.s4_vetting.background import read_light_curve_columns

log = get_logger(__name__)

__all__ = [
    "TEST_DUMP_JITTER",
    "TEST_VERSION",
    "dump_jitter",
    "dump_times",
    "jitter_series",
    "pointing_rows",
]

TIER = 0
TEST_VERSION = "2"
TEST_DUMP_JITTER = "dump_jitter"

HOURS_PER_DAY = 24.0
PPM = 1.0e6
DUMP_BIT = 32
DUMP_CLUSTER_D = 0.5
SEGMENT_GAP_D = 0.5
BIN_H = 1.0
GAP_H = 1.0
MIN_FLANK_H = 12.0
RECOVERY_H = 2.0
RECOVERY_SKIP_H = 0.25
MIN_RECOVERY_CADENCES = 10
MIN_JITTER_CADENCES = 200
MIN_WINDOW_CADENCES = 5
LEVEL1_DURATION_RANGE = (0.5, 2.0)

Metrics = dict[str, MetricValue]


@dataclass(frozen=True)
class _Edges:
    start: float
    end: float
    source: str


def _num(x: float | None) -> float | None:
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def _result(
    event: EventRecord,
    status: VettingStatus,
    metrics: Metrics,
    thresholds: Metrics,
    note: str,
) -> VettingResult:
    return VettingResult(
        event_id=event.event_id,
        tic_id=event.tic_id,
        sector=event.sector,
        tier=TIER,
        test=TEST_DUMP_JITTER,
        status=status,
        metrics={k: _clean(v) for k, v in metrics.items()},
        thresholds=thresholds,
        note=note,
        test_version=TEST_VERSION,
    )


def _clean(value: object) -> MetricValue:
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return _num(float(value))
    return str(value)


def _thresholds(cfg: DumpJitterVetConfig) -> Metrics:
    return {
        "excursion_ratio": cfg.excursion_ratio,
        "excursion_max_duration_h": cfg.excursion_max_duration_h,
        "edge_tolerance_h": cfg.edge_tolerance_h,
        "edge_tolerance_frac": cfg.edge_tolerance_frac,
        "jitter_window_h": cfg.jitter_window_h,
        "wobble_h": cfg.wobble_h,
        "ratio_uncertain": cfg.ratio_uncertain,
        "ratio_fail": cfg.ratio_fail,
        "explained_fail": cfg.explained_fail,
        "explained_uncertain": cfg.explained_uncertain,
        "recovery_uncertain": cfg.recovery_uncertain,
        "recovery_use_sap": cfg.recovery_use_sap,
        "regression_span_d": cfg.regression_span_d,
    }


def dump_times(time: np.ndarray, quality: np.ndarray, dump_bit: int = DUMP_BIT) -> list[float]:
    t = np.asarray(time, dtype=np.float64)
    q = np.asarray(quality).astype(np.int64)
    flagged = np.sort(t[np.isfinite(t) & ((q & dump_bit) != 0)])
    out: list[float] = []
    for value in flagged.tolist():
        if not out or value - out[-1] > DUMP_CLUSTER_D:
            out.append(float(value))
    return out


def _rolling_rms(time: np.ndarray, series: np.ndarray, window_d: float) -> np.ndarray:
    out = np.full(series.shape, np.nan)
    finite = np.isfinite(series) & np.isfinite(time)
    if int(finite.sum()) < 3:
        return out
    t, y = time[finite], series[finite]
    half = 0.5 * window_d
    lo = np.searchsorted(t, t - half, side="left")
    hi = np.searchsorted(t, t + half, side="right")
    csum = np.concatenate(([0.0], np.cumsum(y)))
    csq = np.concatenate(([0.0], np.cumsum(y * y)))
    count = (hi - lo).astype(np.float64)
    mean = (csum[hi] - csum[lo]) / count
    var = (csq[hi] - csq[lo]) / count - mean * mean
    out[finite] = np.sqrt(np.maximum(var, 0.0))
    return out


def jitter_series(
    time: np.ndarray, pos1: np.ndarray | None, pos2: np.ndarray | None, window_h: float
) -> np.ndarray | None:
    if pos1 is None and pos2 is None:
        return None
    window_d = window_h / HOURS_PER_DAY
    parts = []
    for pos in (pos1, pos2):
        if pos is None:
            continue
        parts.append(_rolling_rms(time, np.asarray(pos, dtype=np.float64), window_d))
    if not parts:
        return None
    stacked = np.vstack(parts)
    with np.errstate(invalid="ignore"):
        combined = np.sqrt(np.nansum(stacked**2, axis=0))
    combined[~np.isfinite(stacked).any(axis=0)] = np.nan
    return combined


def _edges(event: EventRecord, level1: Mapping[str, float] | None) -> _Edges:
    half = 0.5 * event.duration_h / HOURS_PER_DAY
    if level1:
        t0 = _num(level1.get("trap_t0"))
        dur = _num(level1.get("trap_duration_h"))
        if t0 is not None and dur is not None and dur > 0.0 and event.duration_h > 0.0:
            ratio = dur / event.duration_h
            if LEVEL1_DURATION_RANGE[0] <= ratio <= LEVEL1_DURATION_RANGE[1]:
                return _Edges(
                    t0 - 0.5 * dur / HOURS_PER_DAY, t0 + 0.5 * dur / HOURS_PER_DAY, "level1"
                )
    return _Edges(event.t0 - half, event.t0 + half, "search")


def _segment_bounds(good_time: np.ndarray, t0: float) -> tuple[float, float] | None:
    if good_time.size == 0:
        return None
    breaks = np.flatnonzero(np.diff(good_time) > SEGMENT_GAP_D)
    starts = np.concatenate(([good_time[0]], good_time[breaks + 1]))
    ends = np.concatenate((good_time[breaks], [good_time[-1]]))
    k = int(np.searchsorted(starts, t0, side="right")) - 1
    if k < 0:
        return float(starts[0]), float(ends[0])
    return float(starts[k]), float(ends[k])


def _mean_in(time: np.ndarray, values: np.ndarray, lo: float, hi: float) -> tuple[float, int]:
    sel = (time >= lo) & (time <= hi) & np.isfinite(values)
    n = int(sel.sum())
    return (float(np.mean(values[sel])) if n else math.nan), n


def _recovery(time: np.ndarray, flux: np.ndarray, dump: float, depth_frac: float) -> float | None:
    skip = RECOVERY_SKIP_H / HOURS_PER_DAY
    span = RECOVERY_H / HOURS_PER_DAY
    before, n_before = _mean_in(time, flux, dump - span, dump - skip)
    after, n_after = _mean_in(time, flux, dump + skip, dump + span)
    if n_before < MIN_RECOVERY_CADENCES or n_after < MIN_RECOVERY_CADENCES:
        return None
    if not (math.isfinite(before) and math.isfinite(after) and depth_frac > 0.0):
        return None
    return (after - before) / depth_frac


def _bin_means(
    time: np.ndarray, values: np.ndarray, centre: float, span_d: float
) -> tuple[np.ndarray, np.ndarray]:
    bin_d = BIN_H / HOURS_PER_DAY
    sel = np.isfinite(values) & (np.abs(time - centre) <= span_d)
    if not sel.any():
        return np.empty(0), np.empty(0)
    index = np.floor((time[sel] - (centre - span_d)) / bin_d).astype(np.int64)
    n_bins = int(index.max()) + 1
    counts = np.bincount(index, minlength=n_bins).astype(np.float64)
    totals = np.bincount(index, weights=values[sel], minlength=n_bins)
    times = np.bincount(index, weights=time[sel], minlength=n_bins)
    keep = counts >= 0.5 * bin_d / max(float(np.median(np.diff(time[sel]))), 1e-6)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = totals / np.maximum(counts, 1.0)
        centres = times / np.maximum(counts, 1.0)
    return centres[keep], means[keep]


def _explained_fraction(
    time: np.ndarray,
    sap: np.ndarray,
    jitter: np.ndarray,
    edges: _Edges,
    t0: float,
    duration_h: float,
    cfg: DumpJitterVetConfig,
) -> dict[str, float | None]:
    out: dict[str, float | None] = {
        "sap_dip_ppm": None,
        "jitter_predicted_dip_ppm": None,
        "explained_fraction": None,
        "jitter_flux_slope": None,
        "n_regression_bins": None,
    }
    span = cfg.regression_span_d
    both = np.isfinite(sap) & np.isfinite(jitter)
    tb, yb = _bin_means(time, np.where(both, sap, np.nan), t0, span)
    _, xb = _bin_means(time, np.where(both, jitter**2, np.nan), t0, span)
    if tb.size == 0 or tb.size != xb.size:
        return out
    pad = GAP_H / HOURS_PER_DAY
    inside = (tb >= edges.start - pad) & (tb <= edges.end + pad)
    flank_w = max(MIN_FLANK_H, duration_h) / HOURS_PER_DAY
    left = (tb < edges.start - pad) & (tb >= edges.start - pad - flank_w)
    right = (tb > edges.end + pad) & (tb <= edges.end + pad + flank_w)
    fit = ~inside & np.isfinite(yb) & np.isfinite(xb)
    n_fit = int(fit.sum())
    out["n_regression_bins"] = float(n_fit)
    in_dip = inside & np.isfinite(yb) & np.isfinite(xb) & (tb >= edges.start) & (tb <= edges.end)
    flanks = (left | right) & np.isfinite(yb) & np.isfinite(xb)
    if n_fit < cfg.min_regression_bins or int(in_dip.sum()) < 1 or int(flanks.sum()) < 2:
        return out
    tau = tb - t0
    design = np.column_stack([np.ones(n_fit), xb[fit], tau[fit], tau[fit] ** 2])
    coef, *_ = np.linalg.lstsq(design, yb[fit], rcond=None)
    slope = float(coef[1])
    observed = float(np.mean(yb[flanks]) - np.mean(yb[in_dip]))
    predicted = -slope * float(np.mean(xb[in_dip]) - np.mean(xb[flanks]))
    out["sap_dip_ppm"] = observed * PPM
    out["jitter_predicted_dip_ppm"] = predicted * PPM
    out["jitter_flux_slope"] = slope
    if observed > 0.0:
        out["explained_fraction"] = predicted / observed
    return out


def _normalised(values: np.ndarray) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return values
    median = float(np.median(finite))
    return values / median if median > 0.0 else values


def _hours(value_d: float) -> float:
    return value_d * HOURS_PER_DAY


def dump_jitter(
    event: EventRecord,
    time: np.ndarray,
    sap_flux: np.ndarray | None,
    pdcsap_flux: np.ndarray | None,
    pos_corr1: np.ndarray | None,
    pos_corr2: np.ndarray | None,
    quality: np.ndarray | None,
    quality_bitmask: int,
    cfg: DumpJitterVetConfig,
    level1: Mapping[str, float] | None = None,
) -> VettingResult:
    thr = _thresholds(cfg)
    if not (math.isfinite(event.t0) and math.isfinite(event.duration_h) and event.duration_h > 0.0):
        return _result(event, "not_run", {}, thr, "event time or duration invalid")
    if time is None or quality is None or pdcsap_flux is None:
        return _result(event, "not_run", {}, thr, "TIME, QUALITY or PDCSAP_FLUX is not available")
    t_all = np.asarray(time, dtype=np.float64)
    q_all = np.asarray(quality).astype(np.int64)
    dumps = dump_times(t_all, q_all)
    good = np.isfinite(t_all) & ((q_all & int(quality_bitmask)) == 0)
    order = np.argsort(t_all, kind="stable")
    good = good[order]
    t = t_all[order][good]
    pdc = _normalised(np.asarray(pdcsap_flux, dtype=np.float64)[order][good])
    sap = (
        _normalised(np.asarray(sap_flux, dtype=np.float64)[order][good])
        if sap_flux is not None
        else None
    )
    edges = _edges(event, level1)
    duration_h = _hours(edges.end - edges.start)
    tol_d = max(cfg.edge_tolerance_h, cfg.edge_tolerance_frac * duration_h) / HOURS_PER_DAY
    metrics: Metrics = {
        "edge_source": edges.source,
        "dip_start": edges.start,
        "dip_end": edges.end,
        "tolerance_h": _hours(tol_d),
        "n_dumps": len(dumps),
    }
    bounds = _segment_bounds(t, event.t0)
    unobserved: list[str] = []
    if bounds is None:
        return _result(event, "not_run", metrics, thr, "no usable cadences")
    seg_start, seg_end = bounds
    metrics["segment_start"] = seg_start
    metrics["segment_end"] = seg_end
    cadence_d = float(np.median(np.diff(t))) if t.size > 2 else 2.0 / 1440.0
    if edges.start < seg_start - cadence_d:
        unobserved.append("ingress")
    if edges.end > seg_end + cadence_d:
        unobserved.append("egress")
    near = [d for d in dumps if edges.start - tol_d <= d <= edges.end + tol_d]
    at_start = [d for d in near if abs(d - edges.start) <= tol_d]
    at_end = [d for d in near if abs(d - edges.end) <= tol_d]
    inside = [d for d in near if edges.start + tol_d < d < edges.end - tol_d]
    metrics["n_dumps_near"] = len(near)
    metrics["dump_at_start"] = bool(at_start)
    metrics["dump_at_end"] = bool(at_end)
    metrics["dump_inside"] = bool(inside)
    metrics["unobserved_edges"] = ",".join(unobserved)
    if near:
        nearest = min(near, key=lambda d: abs(d - event.t0))
        metrics["nearest_dump_btjd"] = nearest
        metrics["nearest_dump_from_end_h"] = _hours(nearest - edges.end)
        metrics["nearest_dump_from_start_h"] = _hours(nearest - edges.start)
    elif dumps:
        metrics["nearest_dump_h"] = _hours(min(abs(d - event.t0) for d in dumps))
    jitter = jitter_series(
        t,
        None if pos_corr1 is None else np.asarray(pos_corr1, float)[order][good],
        None if pos_corr2 is None else np.asarray(pos_corr2, float)[order][good],
        cfg.jitter_window_h,
    )
    ratio: float | None = None
    if jitter is not None and int(np.isfinite(jitter).sum()) >= MIN_JITTER_CADENCES:
        median = float(np.nanmedian(jitter))
        in_win = (t >= edges.start) & (t <= edges.end) & np.isfinite(jitter)
        if median > 0.0 and int(in_win.sum()) >= MIN_WINDOW_CADENCES:
            ratio = float(np.mean(jitter[in_win])) / median
            metrics["jitter_median_px"] = median
            metrics["jitter_window_px"] = float(np.mean(jitter[in_win]))
            metrics["jitter_ratio"] = ratio
            if near:
                dump = near[0] if len(near) == 1 else min(near, key=lambda d: abs(d - event.t0))
                pre = (t >= max(edges.start, dump - cfg.wobble_h / HOURS_PER_DAY)) & (t < dump)
                pre &= np.isfinite(jitter)
                if int(pre.sum()) >= MIN_WINDOW_CADENCES:
                    metrics["jitter_predump_ratio"] = float(np.mean(jitter[pre])) / median
    depth_frac = event.depth_ppm / PPM
    recovery_pdc: float | None = None
    recovery_sap: float | None = None
    well_inside = [
        d
        for d in inside
        if d - edges.start >= RECOVERY_H / HOURS_PER_DAY
        and edges.end - d >= RECOVERY_H / HOURS_PER_DAY
    ]
    if well_inside:
        dump = min(well_inside, key=lambda d: abs(d - event.t0))
        recovery_pdc = _recovery(t, pdc, dump, depth_frac)
        metrics["recovery_pdcsap"] = recovery_pdc
        if sap is not None:
            recovery_sap = _recovery(t, sap, dump, depth_frac)
            metrics["recovery_sap"] = recovery_sap
    explained: float | None = None
    if near and sap is not None and jitter is not None and ratio is not None:
        fit = _explained_fraction(t, sap, jitter, edges, event.t0, duration_h, cfg)
        metrics.update(fit)
        explained = fit.get("explained_fraction")
    from_end = metrics.get("nearest_dump_from_end_h")
    from_end_h = abs(float(from_end)) if isinstance(from_end, int | float) else 0.0
    where = (
        f"a momentum dump lies {from_end_h:.1f} h from the "
        f"dip's end (dip {edges.start:.3f}-{edges.end:.3f}, tolerance {_hours(tol_d):.1f} h)"
        if near
        else "no momentum dump within the dip or its tolerance"
    )
    if (
        near
        and ratio is not None
        and explained is not None
        and ratio >= cfg.ratio_fail
        and explained >= cfg.explained_fail
    ):
        note = (
            f"{where}; pointing jitter in the dip is {ratio:.1f} times the sector median and "
            f"the jitter-flux relation measured away from the dip predicts "
            f"{explained:.0%} of the raw dip, so the dip is image blurring before the dump"
        )
        return _result(event, "fail", metrics, thr, note)
    reasons: list[str] = []
    if unobserved:
        reasons.append(f"the dip's {' and '.join(unobserved)} fall outside the data")
    if at_end:
        reasons.append("the dip ends at a momentum dump")
    recoveries = [recovery_pdc] if not cfg.recovery_use_sap else [recovery_pdc, recovery_sap]
    found = [r for r in recoveries if r is not None]
    recovery = max(found) if found else None
    if well_inside and recovery is not None and recovery >= cfg.recovery_uncertain:
        product = "PDCSAP" if recovery == recovery_pdc else "raw SAP"
        reasons.append(
            f"the {product} flux recovers by {recovery:.0%} of the dip depth at the momentum "
            f"dump inside the dip, as a dump-reset systematic would"
        )
    if near and ratio is not None and ratio >= cfg.ratio_uncertain:
        if explained is not None and explained >= cfg.explained_uncertain:
            reasons.append(
                f"jitter is {ratio:.1f} times the sector median and predicts {explained:.0%} "
                f"of the raw dip"
            )
        elif explained is None:
            reasons.append(
                f"jitter is {ratio:.1f} times the sector median and the jitter-flux relation "
                f"could not be measured"
            )
    if near and ratio is None:
        reasons.append("pointing columns are unavailable, so the jitter could not be measured")
    if (
        ratio is not None
        and ratio >= cfg.excursion_ratio
        and duration_h <= cfg.excursion_max_duration_h
    ):
        reasons.append(
            f"pointing jitter in the dip is {ratio:.1f} times the sector median for a "
            f"{duration_h:.1f} h dip, the signature of a pointing excursion"
        )
    if reasons:
        return _result(event, "uncertain", metrics, thr, f"{where}; " + "; ".join(reasons))
    if near:
        note = (
            f"{where}; the dip is flat across it"
            + (f" (jitter {ratio:.1f} times the sector median" if ratio is not None else "")
            + (
                f", jitter predicts {explained:.0%} of the raw dip)"
                if explained is not None
                else ")"
            )
        )
        return _result(event, "pass", metrics, thr, note)
    return _result(event, "pass", metrics, thr, where)


def _not_run_rows(
    events: Sequence[EventRecord], cfg: DumpJitterVetConfig, note: str
) -> list[VettingResult]:
    return [_result(event, "not_run", {}, _thresholds(cfg), note) for event in events]


def pointing_rows(
    events: Sequence[EventRecord], path: Path | str | None, cfg: SoloConfig
) -> list[VettingResult]:
    settings = cfg.vetting.dump_jitter
    if not events:
        return []
    if not settings.enabled:
        return _not_run_rows(events, settings, "the dump-jitter check is switched off")
    if path is None or not Path(path).is_file():
        return _not_run_rows(events, settings, "SPOC light-curve file is missing")
    try:
        cols = read_light_curve_columns(Path(path))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        log.warning("pointing.read_failed", path=str(path), error=str(exc))
        return _not_run_rows(events, settings, f"SPOC light-curve file could not be read ({exc})")
    if cols.time is None:
        return _not_run_rows(events, settings, "TIME column is missing from the light-curve file")
    rows: list[VettingResult] = []
    for event in events:
        rows.append(
            dump_jitter(
                event,
                cols.time,
                cols.sap,
                cols.pdcsap,
                cols.pos_corr1,
                cols.pos_corr2,
                cols.quality,
                cfg.ingest.quality_bitmask,
                settings,
                event.level1_shape or None,
            )
        )
    return rows
