from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from astropy.timeseries import LombScargle

from solo.models import EventRecord, VettingResult
from solo.stages.s4_vetting.context import VetContext
from solo.stages.s4_vetting.wave import depth_reference, local_depth

__all__ = ["TEST_NAME", "variability"]

TEST_NAME = "variability"
TEST_VERSION = "4"
HOURS_PER_DAY = 24.0
SECONDS_PER_DAY = 86400.0
MIN_WINDOW_HALF_D = 1.5
WINDOW_DURATIONS = 4.0
MIN_BIN_H = 1.0
MAX_BIN_H = 8.0
MIN_BINS = 4
MIN_BIN_FILL = 0.6
MIN_STEPS = 3
MAD_TO_SIGMA = 1.4826
FAIL_RATIO = 1.0
UNCERTAIN_RATIO = 0.7
GLOBAL_FAIL_RATIO = 2.0
GLOBAL_UNCERTAIN_RATIO = 1.75
MINIMUM_RANK = 0.10
GLOBAL_BIN_D = 0.1
GLOBAL_BIN_FILL = 0.5
GLOBAL_MASK_DURATIONS = 1.0
GLOBAL_MASK_PAD_D = 0.02
GLOBAL_SMOOTH_BINS = 5
GLOBAL_SMOOTH_MIN_BINS = 3
GLOBAL_MIN_BINS = 30
GLOBAL_MIN_CURVE_BINS = 8
GLOBAL_MAX_RANK_GAP_D = 3.0
ROTATION_MIN_PERIOD_D = 0.3
ROTATION_MAX_PERIOD_D = 15.0
ROTATION_HARMONICS = 2
ROTATION_SAMPLES_PER_PEAK = 10
ROTATION_PHASE_POINTS = 200
DEPTH_FLOOR_FRACTION = 0.4
CORE_FRACTION = 0.5

Metrics = dict[str, float | int | str | bool | None]


@dataclass(frozen=True)
class _Verdict:
    status: str
    note: str
    metrics: Metrics


@dataclass(frozen=True)
class _Modulation:
    amplitude: float
    period_d: float
    rank_model: float
    rank_curve: float
    n_bins: int

    @property
    def rank(self) -> float:
        ranks = [value for value in (self.rank_model, self.rank_curve) if math.isfinite(value)]
        return min(ranks) if ranks else math.nan


def _row(
    ctx: VetContext,
    status: str,
    note: str,
    metrics: Metrics | None = None,
) -> VettingResult:
    return VettingResult(
        event_id=ctx.event.event_id,
        tic_id=ctx.event.tic_id,
        sector=ctx.event.sector,
        tier=0,
        test=TEST_NAME,
        status=status,  # type: ignore[arg-type]
        metrics=metrics or {},
        thresholds={
            "fail_ratio": FAIL_RATIO,
            "uncertain_ratio": UNCERTAIN_RATIO,
            "global_fail_ratio": GLOBAL_FAIL_RATIO,
            "global_uncertain_ratio": GLOBAL_UNCERTAIN_RATIO,
            "minimum_rank": MINIMUM_RANK,
        },
        note=note,
        test_version=TEST_VERSION,
    )


def _local_swing(ctx: VetContext, time: np.ndarray, flux: np.ndarray, depth: float) -> _Verdict:
    event, lc = ctx.event, ctx.lc
    bin_d = float(np.clip(event.duration_h, MIN_BIN_H, MAX_BIN_H)) / HOURS_PER_DAY
    half = max(MIN_WINDOW_HALF_D, WINDOW_DURATIONS * event.duration_h / HOURS_PER_DAY)
    clear = event.duration_h / (2.0 * HOURS_PER_DAY) + bin_d
    offset = np.abs(time - event.t0)
    outside = (offset <= half) & (offset > clear)
    for other in ctx.star_events:
        if other.event_id == event.event_id or not other.above_threshold:
            continue
        if not math.isfinite(other.t0):
            continue
        reach = other.duration_h / (2.0 * HOURS_PER_DAY) + bin_d
        outside &= np.abs(time - other.t0) > reach
    per_bin = max(1.0, bin_d / (lc.cadence_s / SECONDS_PER_DAY))
    index = np.floor((time[outside] - (event.t0 - half)) / bin_d).astype(np.int64)
    values = flux[outside]
    keys: list[int] = []
    means: list[float] = []
    for key in np.unique(index):
        selected = index == key
        if int(selected.sum()) >= MIN_BIN_FILL * per_bin:
            keys.append(int(key))
            means.append(float(values[selected].mean()))
    if len(means) < MIN_BINS:
        return _Verdict(
            "not_run", "too little data around the event to judge the star's variability", {}
        )
    swing = max(means) - min(means)
    curvature = [
        means[i + 2] - 2.0 * means[i + 1] + means[i]
        for i in range(len(means) - 2)
        if keys[i + 2] - keys[i] == 2
    ]
    noise_range = 0.0
    if len(curvature) >= MIN_STEPS:
        sigma_bin = MAD_TO_SIGMA * float(np.median(np.abs(curvature))) / math.sqrt(6.0)
        noise_range = 2.0 * sigma_bin * math.sqrt(2.0 * math.log(len(means)))
    excess = max(0.0, swing - noise_range)
    ratio = excess / depth
    metrics: Metrics = {
        "swing_ppm": round(swing * 1.0e6, 1),
        "noise_ppm": round(noise_range * 1.0e6, 1),
        "excess_ppm": round(excess * 1.0e6, 1),
        "depth_ppm": round(depth * 1.0e6, 1),
        "ratio": round(ratio, 3),
        "n_bins": len(means),
        "bin_h": round(bin_d * HOURS_PER_DAY, 2),
        "window_d": round(half, 2),
    }
    if ratio >= FAIL_RATIO:
        return _Verdict(
            "fail",
            f"the star's own brightness varies by {excess * 1e6:,.0f} ppm around this time, "
            f"as much as the {depth * 1e6:,.0f} ppm dip: likely stellar variability, not a transit",
            metrics,
        )
    if ratio >= UNCERTAIN_RATIO:
        return _Verdict(
            "uncertain",
            f"the star varies by {excess * 1e6:,.0f} ppm around this time, a large fraction of "
            f"the {depth * 1e6:,.0f} ppm dip",
            metrics,
        )
    return _Verdict("pass", "the star is steady compared with the dip", metrics)


def _running_median(values: np.ndarray) -> np.ndarray:
    half = GLOBAL_SMOOTH_BINS // 2
    padded = np.pad(values, (half, half), constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, GLOBAL_SMOOTH_BINS)
    enough = np.isfinite(windows).sum(axis=1) >= GLOBAL_SMOOTH_MIN_BINS
    smooth = np.full(values.size, np.nan)
    if enough.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            smooth[enough] = np.nanmedian(windows[enough], axis=1)
    return smooth


def _curve_rank(centers: np.ndarray, smooth: np.ndarray, t0: float) -> float:
    if centers.size < GLOBAL_MIN_CURVE_BINS or t0 < centers[0] or t0 > centers[-1]:
        return math.nan
    after = int(np.searchsorted(centers, t0))
    left = centers[max(after - 1, 0)]
    right = centers[min(after, centers.size - 1)]
    if right - left > GLOBAL_MAX_RANK_GAP_D:
        return math.nan
    level = float(np.interp(t0, centers, smooth))
    return float(np.mean(smooth < level))


def _slow_modulation(ctx: VetContext, time: np.ndarray, flux: np.ndarray) -> _Modulation | None:
    event = ctx.event
    keep = np.ones(time.size, dtype=bool)
    masked: list[EventRecord] = [event]
    masked.extend(
        other
        for other in ctx.star_events
        if other.event_id != event.event_id and other.above_threshold
    )
    for item in masked:
        if not (math.isfinite(item.t0) and item.duration_h > 0.0):
            continue
        reach = GLOBAL_MASK_DURATIONS * item.duration_h / HOURS_PER_DAY + GLOBAL_MASK_PAD_D
        keep &= np.abs(time - item.t0) > reach
    if not keep.any():
        return None
    start = float(np.floor(time.min() / GLOBAL_BIN_D) * GLOBAL_BIN_D)
    index = np.floor((time[keep] - start) / GLOBAL_BIN_D).astype(np.int64)
    n_slots = int(index.max()) + 1
    counts = np.bincount(index, minlength=n_slots).astype(np.float64)
    sums = np.bincount(index, weights=flux[keep], minlength=n_slots)
    expected = GLOBAL_BIN_D * SECONDS_PER_DAY / ctx.lc.cadence_s
    full = counts >= GLOBAL_BIN_FILL * expected
    if int(full.sum()) < GLOBAL_MIN_BINS:
        return None
    centers = start + (np.arange(n_slots) + 0.5) * GLOBAL_BIN_D
    values = np.full(n_slots, np.nan)
    values[full] = sums[full] / counts[full]
    smooth = _running_median(values)
    good = np.isfinite(smooth)
    rank_curve = _curve_rank(centers[good], smooth[good], event.t0)
    t_fit, y_fit = centers[full], values[full]
    ls = LombScargle(t_fit, y_fit, nterms=ROTATION_HARMONICS)
    frequency, power = ls.autopower(
        minimum_frequency=1.0 / ROTATION_MAX_PERIOD_D,
        maximum_frequency=1.0 / ROTATION_MIN_PERIOD_D,
        samples_per_peak=ROTATION_SAMPLES_PER_PEAK,
    )
    if frequency.size == 0 or not np.any(np.isfinite(power)):
        return None
    best = float(frequency[int(np.nanargmax(power))])
    period = 1.0 / best
    phase = start + period * np.arange(ROTATION_PHASE_POINTS) / ROTATION_PHASE_POINTS
    cycle = ls.model(phase, best)
    amplitude = float(cycle.max() - cycle.min())
    at_event = float(ls.model(np.array([event.t0]), best)[0])
    observed = ls.model(centers[good], best) if good.any() else cycle
    rank_model = float(np.mean(observed < at_event))
    if not (math.isfinite(amplitude) and math.isfinite(period)):
        return None
    return _Modulation(amplitude, period, rank_model, rank_curve, int(full.sum()))


def _global_verdict(modulation: _Modulation, depth: float) -> _Verdict:
    ratio = modulation.amplitude / depth
    at_minimum = math.isfinite(modulation.rank) and modulation.rank <= MINIMUM_RANK
    metrics: Metrics = {
        "global_pp_ppm": round(modulation.amplitude * 1.0e6, 1),
        "global_ratio": round(ratio, 3),
        "global_period_d": round(modulation.period_d, 2),
        "event_rank": round(modulation.rank, 3) if math.isfinite(modulation.rank) else None,
        "event_rank_model": round(modulation.rank_model, 3),
        "event_rank_curve": (
            round(modulation.rank_curve, 3) if math.isfinite(modulation.rank_curve) else None
        ),
        "at_minimum": at_minimum,
        "global_bins": modulation.n_bins,
    }
    span = (
        f"the star's slow variability spans {modulation.amplitude * 1e6:,.0f} ppm peak to peak "
        f"(period about {modulation.period_d:.1f} d), {ratio:.1f} times the "
        f"{depth * 1e6:,.0f} ppm dip"
    )
    if ratio >= GLOBAL_FAIL_RATIO and at_minimum:
        return _Verdict(
            "fail",
            f"{span}, and the dip sits at a minimum of it: likely rotational, not a transit",
            metrics,
        )
    if ratio >= GLOBAL_UNCERTAIN_RATIO:
        return _Verdict("uncertain", span, metrics)
    return _Verdict("pass", "the star's slow variability is small compared with the dip", metrics)


SEVERITY = {"pass": 0, "uncertain": 1, "fail": 2}


def _combine(local: _Verdict, other: _Verdict | None) -> _Verdict:
    if other is None:
        return local
    merged: Metrics = {**local.metrics, **other.metrics}
    if local.status == "not_run":
        if other.status in ("fail", "uncertain"):
            return _Verdict(other.status, other.note, merged)
        return _Verdict("not_run", local.note, merged)
    if SEVERITY[other.status] > SEVERITY[local.status]:
        return _Verdict(other.status, other.note, merged)
    return _Verdict(local.status, local.note, merged)


def variability(ctx: VetContext) -> VettingResult:
    event, lc = ctx.event, ctx.lc
    depth = event.depth_ppm * 1.0e-6
    if not (math.isfinite(event.t0) and event.duration_h > 0.0 and depth > 0.0):
        return _row(ctx, "not_run", "event time, duration or depth is not usable")
    use = lc.usable & np.isfinite(lc.flux) & np.isfinite(lc.time)
    if int(use.sum()) < MIN_BINS:
        return _row(ctx, "not_run", "too few usable cadences")
    level = float(np.median(lc.flux[use]))
    if not level > 0.0:
        return _row(ctx, "not_run", "light curve level is not positive")
    time = lc.time[use]
    flux = lc.flux[use] / level
    depth_search = depth
    depth_local = local_depth(time, flux, event.t0, event.duration_h, CORE_FRACTION)
    depth = depth_reference(depth_search, depth_local, DEPTH_FLOOR_FRACTION)
    local = _local_swing(ctx, time, flux, depth)
    modulation = _slow_modulation(ctx, time, flux)
    other = None if modulation is None else _global_verdict(modulation, depth)
    result = _combine(local, other)
    metrics: Metrics = {
        **result.metrics,
        "depth_search_ppm": round(depth_search * 1.0e6, 1),
        "depth_local_ppm": (round(depth_local * 1.0e6, 1) if math.isfinite(depth_local) else None),
        "depth_ref_ppm": round(depth * 1.0e6, 1),
    }
    return _row(ctx, result.status, result.note, metrics)
