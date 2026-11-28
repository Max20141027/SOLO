from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from astropy.timeseries import LombScargle

from solo.config import PeriodicWaveVetConfig
from solo.models import EventRecord
from solo.models.vetting import MetricValue, VettingResult, VettingStatus
from solo.stages.s4_vetting.context import VetContext

__all__ = ["TEST_NAME", "TEST_VERSION", "depth_reference", "local_depth", "periodic_wave"]

TEST_NAME = "periodic_wave"
TEST_VERSION = "1"
TIER = 0
HOURS_PER_DAY = 24.0
PPM = 1.0e6
MAD_TO_SIGMA = 1.4826
MASK_PAD_D = 0.02
FLANK_GAP_H = 1.0
FLANK_SPAN_H = 12.0
MIN_FLANK_POINTS = 20
MIN_IN_POINTS = 3
REFINE_STEPS = 41
MIN_BASELINE_CYCLES = 2.0
INFLATED_FRACTION = 0.5

Metrics = dict[str, MetricValue]


@dataclass(frozen=True)
class Mode:
    frequency: float
    a: float
    b: float

    @property
    def amplitude(self) -> float:
        return math.hypot(self.a, self.b)

    def evaluate(self, time: np.ndarray) -> np.ndarray:
        phase = 2.0 * math.pi * self.frequency * time
        return self.a * np.sin(phase) + self.b * np.cos(phase)


def _clean(value: object) -> MetricValue:
    if isinstance(value, bool | str) or value is None:
        return value
    if isinstance(value, int | np.integer):
        return int(value)
    number = float(value)  # type: ignore[arg-type]
    return number if math.isfinite(number) else None


def _thresholds(cfg: PeriodicWaveVetConfig) -> Metrics:
    return {
        "amplitude_fraction": cfg.amplitude_fraction,
        "trough_fraction": cfg.trough_fraction,
        "trough_uncertain_fraction": cfg.trough_uncertain_fraction,
        "residual_fraction": cfg.residual_fraction,
        "fast_frequency_per_d": cfg.fast_frequency_per_d,
        "min_fail_frequency_per_d": cfg.min_fail_frequency_per_d,
        "duration_period_fraction": cfg.duration_period_fraction,
        "red_noise_ratio": cfg.red_noise_ratio,
        "depth_floor_fraction": cfg.depth_floor_fraction,
    }


def _result(
    event: EventRecord, status: VettingStatus, metrics: Metrics, thresholds: Metrics, note: str
) -> VettingResult:
    return VettingResult(
        event_id=event.event_id,
        tic_id=event.tic_id,
        sector=event.sector,
        tier=TIER,
        test=TEST_NAME,
        status=status,
        metrics={k: _clean(v) for k, v in metrics.items()},
        thresholds=thresholds,
        note=note,
        test_version=TEST_VERSION,
    )


def local_depth(
    time: np.ndarray, flux: np.ndarray, t0: float, duration_h: float, core: float = 1.0
) -> float:
    half = duration_h / (2.0 * HOURS_PER_DAY)
    gap = FLANK_GAP_H / HOURS_PER_DAY
    span = FLANK_SPAN_H / HOURS_PER_DAY
    offset = np.abs(time - t0)
    inside = offset <= half * core
    flank = (offset > half + gap) & (offset <= half + gap + span)
    if int(inside.sum()) < MIN_IN_POINTS or int(flank.sum()) < MIN_FLANK_POINTS:
        return math.nan
    return float(np.median(flux[flank]) - np.mean(flux[inside]))


def depth_reference(depth_search: float, depth_local: float, floor_fraction: float) -> float:
    if not (math.isfinite(depth_local) and depth_local > 0.0):
        return depth_search
    if depth_local >= INFLATED_FRACTION * depth_search:
        return depth_search
    return max(depth_local, floor_fraction * depth_search)


def _mask_events(time: np.ndarray, ctx: VetContext, durations: float) -> np.ndarray:
    keep = np.ones(time.size, dtype=bool)
    items = [ctx.event]
    items.extend(
        other
        for other in ctx.star_events
        if other.event_id != ctx.event.event_id and other.above_threshold
    )
    for item in items:
        if not (math.isfinite(item.t0) and item.duration_h > 0.0):
            continue
        reach = durations * item.duration_h / HOURS_PER_DAY + MASK_PAD_D
        keep &= np.abs(time - item.t0) > reach
    return keep


def _fit_mode(time: np.ndarray, resid: np.ndarray, frequency: float) -> Mode:
    phase = 2.0 * math.pi * frequency * time
    design = np.column_stack([np.sin(phase), np.cos(phase), np.ones(time.size)])
    coef, *_ = np.linalg.lstsq(design, resid, rcond=None)
    return Mode(frequency, float(coef[0]), float(coef[1]))


def _modes(time: np.ndarray, values: np.ndarray, cfg: PeriodicWaveVetConfig) -> list[Mode]:
    baseline = float(time.max() - time.min())
    if not baseline > 0.0:
        return []
    f_min = max(cfg.min_frequency_per_d, MIN_BASELINE_CYCLES / baseline)
    f_max = cfg.max_frequency_per_d
    if f_max <= f_min:
        return []
    resid = values - float(np.median(values))
    if not np.any(resid != 0.0):
        return []
    found: list[Mode] = []
    for _ in range(cfg.max_modes):
        ls = LombScargle(time, resid)
        frequency, power = ls.autopower(
            minimum_frequency=f_min,
            maximum_frequency=f_max,
            samples_per_peak=cfg.samples_per_peak,
        )
        if frequency.size == 0 or not np.any(np.isfinite(power)):
            break
        peak = float(frequency[int(np.nanargmax(power))])
        fine = np.linspace(
            max(peak - 1.0 / baseline, f_min), min(peak + 1.0 / baseline, f_max), REFINE_STEPS
        )
        fine_power = LombScargle(time, resid).power(fine)
        if np.any(np.isfinite(fine_power)):
            peak = float(fine[int(np.nanargmax(fine_power))])
        mode = _fit_mode(time, resid, peak)
        if not (math.isfinite(mode.amplitude) and mode.amplitude > 0.0):
            break
        found.append(mode)
        resid = resid - mode.evaluate(time)
        resid -= float(np.median(resid))
    return found


def _events_follow_period(ctx: VetContext, period_d: float, tolerance: float) -> bool:
    times = sorted(
        item.t0
        for item in (ctx.event, *ctx.star_events)
        if item.above_threshold and math.isfinite(item.t0)
    )
    if not (period_d > 0.0 and math.isfinite(period_d)):
        return False
    for i, earlier in enumerate(times):
        for later in times[i + 1 :]:
            cycles = (later - earlier) / period_d
            if cycles >= 0.5 and abs(cycles - round(cycles)) <= tolerance:
                return True
    return False


def _scatter(values: np.ndarray) -> float:
    centre = float(np.median(values))
    return MAD_TO_SIGMA * float(np.median(np.abs(values - centre)))


def _hours(frequency: float) -> float:
    return HOURS_PER_DAY / frequency if frequency > 0.0 else math.inf


def periodic_wave(ctx: VetContext) -> VettingResult:
    event, lc = ctx.event, ctx.lc
    cfg: PeriodicWaveVetConfig = ctx.cfg.vetting.wave
    thr = _thresholds(cfg)
    if not cfg.enabled:
        return _result(event, "not_run", {}, thr, "the periodic-wave check is switched off")
    depth_search = float(event.depth_ppm)
    if not (math.isfinite(event.t0) and event.duration_h > 0.0 and depth_search > 0.0):
        return _result(event, "not_run", {}, thr, "event time, duration or depth is not usable")
    use = lc.usable & np.isfinite(lc.flux) & np.isfinite(lc.time)
    if int(use.sum()) < cfg.min_cadences:
        return _result(event, "not_run", {}, thr, "too few usable cadences for a periodogram")
    time = np.asarray(lc.time[use], dtype=np.float64)
    level = float(np.median(lc.flux[use]))
    if not level > 0.0:
        return _result(event, "not_run", {}, thr, "light curve level is not positive")
    flux = np.asarray(lc.flux[use], dtype=np.float64) / level - 1.0
    keep = _mask_events(time, ctx, cfg.mask_durations)
    if int(keep.sum()) < cfg.min_cadences:
        return _result(event, "not_run", {}, thr, "too few cadences outside the dips")
    modes = _modes(time[keep], flux[keep], cfg)
    depth_loc = local_depth(time, flux, event.t0, event.duration_h) * PPM
    depth_ref = depth_loc if math.isfinite(depth_loc) and depth_loc > 0.0 else depth_search
    snr_ratio = (
        float(event.snr_white) / float(event.snr_emp)
        if math.isfinite(event.snr_white) and math.isfinite(event.snr_emp) and event.snr_emp > 0.0
        else math.nan
    )
    metrics: Metrics = {
        "n_points": int(keep.sum()),
        "n_modes": len(modes),
        "depth_search_ppm": depth_search,
        "depth_local_ppm": depth_loc,
        "depth_ref_ppm": depth_ref,
        "snr_ratio": snr_ratio,
        "scatter_before_ppm": _scatter(flux[keep]) * PPM,
    }
    red_noise = math.isfinite(snr_ratio) and snr_ratio >= cfg.red_noise_ratio
    if not modes:
        metrics["reason"] = "no_wave"
        if red_noise:
            return _result(
                event,
                "uncertain",
                metrics,
                thr,
                f"no regular wave found, but the white-noise signal-to-noise is {snr_ratio:.1f} "
                f"times the empirical one, so the star's noise is correlated (red)",
            )
        return _result(event, "pass", metrics, thr, "no regular wave found in the star")
    model = np.zeros(time.size)
    for mode in modes:
        model += mode.evaluate(time)
    model -= float(np.median(model[keep]))
    resid = flux - model
    half = event.duration_h / (2.0 * HOURS_PER_DAY)
    inside = np.abs(time - event.t0) <= half
    model_at_dip = float(np.mean(model[inside])) * PPM if inside.any() else math.nan
    residual_depth = local_depth(time, resid, event.t0, event.duration_h) * PPM
    dominant = max(modes, key=lambda m: m.amplitude)
    amp = dominant.amplitude * PPM
    f_dom = dominant.frequency
    period_h = _hours(f_dom)
    trough = -model_at_dip / depth_ref if math.isfinite(model_at_dip) else math.nan
    residual_fraction = residual_depth / depth_ref if math.isfinite(residual_depth) else math.nan
    metrics.update(
        {
            "modes": ",".join(f"{m.frequency:.4f}:{m.amplitude * PPM:.0f}" for m in modes),
            "dominant_frequency_per_d": f_dom,
            "dominant_period_h": period_h,
            "dominant_amplitude_ppm": amp,
            "amplitude_fraction": amp / depth_ref if depth_ref > 0.0 else math.nan,
            "model_at_dip_ppm": model_at_dip,
            "trough_fraction": trough,
            "residual_depth_ppm": residual_depth,
            "residual_fraction": residual_fraction,
            "scatter_after_ppm": _scatter(resid[keep]) * PPM,
        }
    )
    fast = f_dom >= cfg.fast_frequency_per_d
    slow_ok = (
        f_dom >= cfg.min_fail_frequency_per_d
        and event.duration_h < cfg.duration_period_fraction * period_h
    )
    wave_like = amp >= cfg.amplitude_fraction * depth_ref and (fast or slow_ok)
    own_train = _events_follow_period(ctx, period_h / HOURS_PER_DAY, cfg.event_spacing_tolerance)
    metrics["events_follow_wave"] = own_train
    describe = (
        f"the star's own regular wave (period {period_h:.2f} h, amplitude {amp:,.0f} ppm, "
        f"{len(modes)} modes) predicts {-model_at_dip:,.0f} ppm of the {depth_ref:,.0f} ppm dip"
        if math.isfinite(model_at_dip)
        else f"the star has a regular wave (period {period_h:.2f} h, amplitude {amp:,.0f} ppm)"
    )
    if (
        wave_like
        and own_train
        and math.isfinite(trough)
        and trough >= cfg.trough_uncertain_fraction
    ):
        metrics["reason"] = "wave_is_events"
        return _result(
            event,
            "uncertain",
            metrics,
            thr,
            f"{describe}, but the star's own dips repeat at that period, so the wave may be the "
            f"dips themselves rather than a cause of them",
        )
    if (
        wave_like
        and math.isfinite(trough)
        and trough >= cfg.trough_fraction
        and math.isfinite(residual_fraction)
        and residual_fraction <= cfg.residual_fraction
    ):
        metrics["reason"] = "wave_trough"
        return _result(
            event,
            "fail",
            metrics,
            thr,
            f"{describe} and only {residual_depth:,.0f} ppm remain once the wave is removed: "
            f"the dip is a trough of the wave, not a transit",
        )
    if wave_like and math.isfinite(trough) and trough >= cfg.trough_uncertain_fraction:
        metrics["reason"] = "wave_partial"
        return _result(
            event,
            "uncertain",
            metrics,
            thr,
            f"{describe}, a large part of it; {residual_depth:,.0f} ppm remain once the wave "
            f"is removed",
        )
    if red_noise:
        metrics["reason"] = "red_noise"
        return _result(
            event,
            "uncertain",
            metrics,
            thr,
            f"the white-noise signal-to-noise is {snr_ratio:.1f} times the empirical one, so the "
            f"star's noise is correlated (red) and the dip's significance is overstated",
        )
    metrics["reason"] = "clean"
    return _result(
        event,
        "pass",
        metrics,
        thr,
        f"the star's regular variation (strongest mode {amp:,.0f} ppm at {period_h:.2f} h) is "
        f"small compared with the {depth_ref:,.0f} ppm dip",
    )
