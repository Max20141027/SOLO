from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pandas as pd

from solo.config import BlurVetConfig, CentroidVetConfig, SoloConfig
from solo.data.tpf import TpfData
from solo.logging import get_logger
from solo.models import EventRecord, VettingResult
from solo.models.vetting import MetricValue, VettingStatus
from solo.stages.s4_vetting.blur import blur_metrics
from solo.stages.s4_vetting.centroid import EDGE_MARGIN_D, centroid_metrics
from solo.stages.s4_vetting.context import VetContext

log = get_logger(__name__)

__all__ = ["TEST_BLUR", "TEST_NAME", "TIER", "centroid", "centroid_null", "pixel_blur"]

TEST_NAME = "centroid"
TEST_BLUR = "pixel_blur"
BLUR_VERSION = "1"
TIER = 2
HOURS_PER_DAY = 24.0
NULL_EXCLUSION_DURATIONS = 2.0
NULL_IN_TRANSIT_HALF_DURATIONS = 0.5
NULL_MASK_FLAG = 1 << 20
NULL_ATTEMPT_FACTOR = 3
MIN_IN_COVERAGE_FRAC = 0.5
NULL_KEYS = (
    "null_shift_sigma_pct",
    "null_shift_sigma_median",
    "null_diff_offset_px_median",
    "null_n",
    "null_diff_peak_snr_pct",
)
INSUFFICIENT_NOTES = {
    "few_cadences": "too few cadences",
    "no_aperture": "no usable aperture pixels",
    "near_data_edge": f"event is within {EDGE_MARGIN_D:.1f} d of a data gap or of the data edge",
    "baseline_coverage": "too little out-of-transit coverage on both sides of the event",
    "no_difference_peak": "the difference image has no positive peak",
}
_RECOVERABLE = (ValueError, ArithmeticError, RuntimeError)


def _number(metrics: dict[str, float | int | bool | str | None], key: str) -> float:
    value = metrics.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return float("nan")
    return float(value)


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _empty_null() -> dict[str, float]:
    nan = float("nan")
    return {
        "null_shift_sigma_pct": nan,
        "null_shift_sigma_median": nan,
        "null_diff_offset_px_median": nan,
        "null_n": 0.0,
        "null_diff_peak_snr_pct": nan,
    }


def _percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else float("nan")


def _median(values: list[float]) -> float:
    return float(np.median(values)) if values else float("nan")


def _null_centres(
    time: np.ndarray, usable: np.ndarray, duration_d: float, n_trials: int, seed: int
) -> list[float]:
    rng = np.random.default_rng(seed)
    candidates = np.flatnonzero(usable)
    chosen: list[float] = []
    for index in rng.permutation(candidates):
        centre = float(time[index])
        if all(abs(centre - other) >= duration_d for other in chosen):
            chosen.append(centre)
            if len(chosen) >= n_trials:
                break
    return chosen


def centroid_null(
    tpf: TpfData,
    event: EventRecord,
    cfg: SoloConfig,
    *,
    seed: int,
    exclude: Sequence[EventRecord] | None = None,
) -> dict[str, float]:
    settings = cfg.vetting.centroid
    if settings.null_trials == 0 or not event.duration_h > 0.0:
        return _empty_null()
    duration_d = event.duration_h / HOURS_PER_DAY
    time = np.asarray(tpf.time, dtype=np.float64)
    quality = np.asarray(tpf.quality)
    with np.errstate(invalid="ignore"):
        offset = np.abs(time - event.t0)
        event_window = offset <= NULL_EXCLUSION_DURATIONS * duration_d
        clear = offset > (NULL_EXCLUSION_DURATIONS + NULL_IN_TRANSIT_HALF_DURATIONS) * duration_d
    usable = np.isfinite(time) & (quality == 0) & clear
    centres = _null_centres(
        time, usable, duration_d, settings.null_trials * NULL_ATTEMPT_FACTOR, seed
    )
    if not centres:
        return _empty_null()
    masked = replace(tpf, quality=np.where(event_window, quality | NULL_MASK_FLAG, quality))
    shifts: list[float] = []
    offsets: list[float] = []
    peaks: list[float] = []
    evaluated = 0
    for centre in centres:
        metrics = centroid_metrics(
            masked, event.model_copy(update={"t0": centre}), cfg, None, exclude=exclude
        )
        if metrics.get("insufficient_data"):
            continue
        shift = _number(metrics, "shift_sigma")
        diff_offset = _number(metrics, "diff_offset_px")
        peak = _number(metrics, "diff_peak_snr")
        if math.isfinite(shift) and math.isfinite(diff_offset):
            shifts.append(shift)
            offsets.append(diff_offset)
        if math.isfinite(peak):
            peaks.append(peak)
        evaluated += 1
        if evaluated >= settings.null_trials:
            break
    if not shifts and not peaks:
        return _empty_null()
    return {
        "null_shift_sigma_pct": _percentile(shifts, settings.null_percentile),
        "null_shift_sigma_median": _median(shifts),
        "null_diff_offset_px_median": _median(offsets),
        "null_n": float(len(shifts)),
        "null_diff_peak_snr_pct": _percentile(peaks, settings.null_percentile),
    }


def _thresholds(settings: CentroidVetConfig) -> dict[str, MetricValue]:
    return {
        "shift_sigma_fail": settings.shift_sigma_fail,
        "shift_sigma_uncertain": settings.shift_sigma_uncertain,
        "diff_offset_px_fail": settings.diff_offset_px_fail,
        "diff_fail_snr": settings.diff_fail_snr,
        "diff_fail_offset_px": settings.diff_fail_offset_px,
        "min_diff_peak_snr": settings.min_diff_peak_snr,
        "min_in_cadences": settings.min_in_cadences,
        "min_out_cadences": settings.min_out_cadences,
        "min_in_coverage_frac": MIN_IN_COVERAGE_FRAC,
        "null_trials": settings.null_trials,
        "null_percentile": settings.null_percentile,
    }


def _result(
    ctx: VetContext,
    status: VettingStatus,
    note: str,
    metrics: dict[str, MetricValue] | None = None,
    thresholds: dict[str, MetricValue] | None = None,
) -> VettingResult:
    return VettingResult(
        event_id=ctx.event.event_id,
        tic_id=ctx.event.tic_id,
        sector=ctx.event.sector,
        tier=TIER,
        test=TEST_NAME,
        status=status,
        metrics=metrics or {},
        thresholds=thresholds or {},
        note=note,
    )


def _describe(
    shift_sigma: float,
    effective: float,
    offset_px: float,
    peak_snr: float,
    settings: CentroidVetConfig,
) -> str:
    shift_text = (
        f"centroid shift {shift_sigma:.1f} sigma (limit {effective:.1f})"
        if math.isfinite(shift_sigma)
        else "centroid shift unavailable"
    )
    return (
        f"{shift_text}, difference-image "
        f"centroid {offset_px:.2f} px from the target (limit {settings.diff_offset_px_fail:.2f}), "
        f"difference-image peak SNR {peak_snr:.1f} (minimum {settings.min_diff_peak_snr:.1f})"
    )


def _floored(setting: float, null_value: float) -> float:
    return max(setting, null_value) if math.isfinite(null_value) else setting


def centroid(
    ctx: VetContext,
    tpf: TpfData | None,
    sources: pd.DataFrame | None = None,
    *,
    seed: int = 0,
) -> VettingResult:
    event = ctx.event
    settings = ctx.cfg.vetting.centroid
    thresholds = _thresholds(settings)
    if tpf is None:
        return _result(ctx, "not_run", "no TPF", thresholds=thresholds)
    if tpf.sector not in (0, event.sector) or tpf.tic_id not in (0, event.tic_id):
        return _result(
            ctx,
            "not_run",
            f"TPF is for TIC {tpf.tic_id} sector {tpf.sector}, event is TIC {event.tic_id} "
            f"sector {event.sector}",
            thresholds=thresholds,
        )
    others = [other for other in ctx.star_events if other.event_id != event.event_id]
    try:
        metrics = centroid_metrics(tpf, event, ctx.cfg, sources, exclude=others)
    except _RECOVERABLE as exc:
        log.warning("vetting.centroid_failed", event_id=event.event_id, error=str(exc))
        return _result(ctx, "not_run", f"centroid metrics failed: {exc}", thresholds=thresholds)
    if metrics.get("insufficient_data"):
        reason = str(metrics.get("insufficient_reason") or "few_cadences")
        return _result(
            ctx, "uncertain", INSUFFICIENT_NOTES.get(reason, reason), dict(metrics), thresholds
        )
    try:
        null = centroid_null(tpf, event, ctx.cfg, seed=seed, exclude=others)
    except _RECOVERABLE as exc:
        log.warning("vetting.centroid_null_failed", event_id=event.event_id, error=str(exc))
        null = _empty_null()
    nan = float("nan")
    null_pct = null["null_shift_sigma_pct"]
    null_snr = null.get("null_diff_peak_snr_pct", nan)
    effective_fail = _floored(settings.shift_sigma_fail, null_pct)
    effective_uncertain = _floored(settings.shift_sigma_uncertain, null_pct)
    effective_snr = _floored(settings.diff_fail_snr, null_snr)
    thresholds["null_shift_sigma_pct"] = _finite_or_none(null_pct)
    thresholds["effective_shift_sigma_fail"] = effective_fail
    thresholds["effective_shift_sigma_uncertain"] = effective_uncertain
    thresholds["null_diff_peak_snr_pct"] = _finite_or_none(null_snr)
    thresholds["effective_diff_fail_snr"] = effective_snr
    merged: dict[str, MetricValue] = {
        key: _finite_or_none(value) if isinstance(value, float) else value
        for key, value in metrics.items()
    }
    merged.update({key: _finite_or_none(null.get(key, nan)) for key in NULL_KEYS})
    shift_sigma = _number(metrics, "shift_sigma")
    offset_px = _number(metrics, "diff_offset_px")
    peak_snr = _number(metrics, "diff_peak_snr")
    coverage = _number(metrics, "in_coverage_frac")
    if not (math.isfinite(offset_px) and math.isfinite(peak_snr)):
        return _result(ctx, "uncertain", "non-finite centroid statistic", merged, thresholds)
    shift_known = math.isfinite(shift_sigma)
    summary = _describe(shift_sigma, effective_fail, offset_px, peak_snr, settings)
    shift_trips = shift_known and shift_sigma > effective_fail
    offset_trips = offset_px > settings.diff_offset_px_fail
    snr_ok = peak_snr >= settings.min_diff_peak_snr
    if peak_snr >= effective_snr and offset_px >= settings.diff_fail_offset_px:
        return _result(
            ctx,
            "fail",
            f"difference image is strongly off the target: {summary}",
            merged,
            thresholds,
        )
    if shift_trips and offset_trips and snr_ok:
        return _result(
            ctx, "fail", f"transit signal is off the target: {summary}", merged, thresholds
        )
    if not shift_known:
        return _result(
            ctx,
            "uncertain",
            f"aperture centroid is unavailable: {summary}",
            merged,
            thresholds,
        )
    elevated = shift_sigma >= effective_uncertain
    if elevated or shift_trips != offset_trips or not snr_ok:
        return _result(
            ctx,
            "uncertain",
            f"centroid evidence is not conclusive: {summary}",
            merged,
            thresholds,
        )
    if math.isfinite(coverage) and coverage < MIN_IN_COVERAGE_FRAC:
        return _result(
            ctx,
            "uncertain",
            f"only {coverage:.0%} of the expected in-transit cadences are present: {summary}",
            merged,
            thresholds,
        )
    return _result(ctx, "pass", f"signal is on the target: {summary}", merged, thresholds)


BLUR_INSUFFICIENT_NOTES = {
    **INSUFFICIENT_NOTES,
    "saturated": "the star is saturated, so the image shape cannot be tested",
    "few_pixels": "too few usable pixels around the star",
}


def _blur_thresholds(settings: BlurVetConfig) -> dict[str, MetricValue]:
    return {
        "blur_sigma_px": settings.blur_sigma_px,
        "core_pixels": settings.core_pixels,
        "box_half_px": settings.box_half_px,
        "dimming_min_sigma": settings.dimming_min_sigma,
        "blur_uncertain_sigma": settings.blur_uncertain_sigma,
        "blur_fail_sigma": settings.blur_fail_sigma,
        "blur_fail_fraction": settings.blur_fail_fraction,
        "concentration_fail_sigma": settings.concentration_fail_sigma,
        "concentration_uncertain_sigma": settings.concentration_uncertain_sigma,
        "ring_gain_fail": settings.ring_gain_fail,
        "null_windows": settings.null_windows,
        "moved_fail_share": settings.moved_fail_share,
        "moved_fail_sigma": settings.moved_fail_sigma,
        "moved_uncertain_share": settings.moved_uncertain_share,
        "moved_uncertain_sigma": settings.moved_uncertain_sigma,
        "moved_max_share": settings.moved_max_share,
        "stamp_conserved_sigma": settings.stamp_conserved_sigma,
    }


def _blur_result(
    ctx: VetContext,
    status: VettingStatus,
    note: str,
    metrics: dict[str, MetricValue] | None = None,
    thresholds: dict[str, MetricValue] | None = None,
) -> VettingResult:
    return VettingResult(
        event_id=ctx.event.event_id,
        tic_id=ctx.event.tic_id,
        sector=ctx.event.sector,
        tier=TIER,
        test=TEST_BLUR,
        status=status,
        metrics=metrics or {},
        thresholds=thresholds or {},
        note=note,
        test_version=BLUR_VERSION,
    )


def _blur_summary(m: dict[str, float | int | bool | str | None]) -> str:
    dim = _number(m, "dim_ppm")
    dim_sigma = _number(m, "dim_sigma_ppm")
    dim_z = _number(m, "dim_z")
    blur_z = _number(m, "blur_z")
    share = _number(m, "blur_share")
    conc_z = _number(m, "concentration_z")
    n_null = (
        int(_number(m, "concentration_null_n"))
        if math.isfinite(_number(m, "concentration_null_n"))
        else 0
    )
    share_text = f"{share:.0%}" if math.isfinite(share) else "n/a"
    conc_text = f"{conc_z:+.1f} sigma" if math.isfinite(conc_z) else "unmeasured"
    return (
        f"star-shaped dimming {dim:.0f} +/- {dim_sigma:.0f} ppm once blurring and shifts are "
        f"allowed for ({dim_z:.1f} sigma), blur term {blur_z:.1f} sigma explaining {share_text} of "
        f"the aperture loss, image concentration change {conc_text} against {n_null} null windows"
    )


def pixel_blur(ctx: VetContext, tpf: TpfData | None, *, seed: int = 0) -> VettingResult:
    event = ctx.event
    settings = ctx.cfg.vetting.blur
    thresholds = _blur_thresholds(settings)
    if not settings.enabled:
        return _blur_result(ctx, "not_run", "the blur check is switched off", thresholds=thresholds)
    if tpf is None:
        return _blur_result(ctx, "not_run", "no TPF", thresholds=thresholds)
    if tpf.sector not in (0, event.sector) or tpf.tic_id not in (0, event.tic_id):
        return _blur_result(
            ctx,
            "not_run",
            f"TPF is for TIC {tpf.tic_id} sector {tpf.sector}, event is TIC {event.tic_id} "
            f"sector {event.sector}",
            thresholds=thresholds,
        )
    others = [other for other in ctx.star_events if other.event_id != event.event_id]
    try:
        found = blur_metrics(tpf, event, ctx.cfg, exclude=others, seed=seed)
    except _RECOVERABLE as exc:
        log.warning("vetting.blur_failed", event_id=event.event_id, error=str(exc))
        return _blur_result(ctx, "not_run", f"blur metrics failed: {exc}", thresholds=thresholds)
    merged: dict[str, MetricValue] = {
        key: _finite_or_none(value) if isinstance(value, float) else value
        for key, value in found.values.items()
    }
    if found.insufficient:
        reason = str(found.values.get("insufficient_reason") or "few_cadences")
        return _blur_result(
            ctx, "uncertain", BLUR_INSUFFICIENT_NOTES.get(reason, reason), merged, thresholds
        )
    dim_z = _number(found.values, "dim_z")
    blur_z = _number(found.values, "blur_z")
    share = _number(found.values, "blur_share")
    conc_z = _number(found.values, "concentration_z")
    ring = _number(found.values, "ring_gain")
    moved = _number(found.values, "moved_share")
    moved_z = _number(found.values, "outside_z")
    stamp_z = _number(found.values, "stamp_z")
    moved_ok = (
        math.isfinite(moved)
        and math.isfinite(moved_z)
        and math.isfinite(stamp_z)
        and moved <= settings.moved_max_share
        and abs(stamp_z) <= settings.stamp_conserved_sigma
    )
    moved_fail = (
        moved_ok and moved >= settings.moved_fail_share and moved_z >= settings.moved_fail_sigma
    )
    shift_z = max(abs(_number(found.values, "shift_x_z")), abs(_number(found.values, "shift_y_z")))
    summary = _blur_summary(found.values)
    dim_ok = dim_z >= settings.dimming_min_sigma
    if moved_fail and math.isfinite(shift_z) and shift_z >= blur_z:
        return _blur_result(
            ctx,
            "fail",
            f"the light the aperture lost reappeared in the surrounding pixels ({moved:.0%} of "
            f"it, {moved_z:.1f} sigma): the image moved, the star did not dim; {summary}",
            merged,
            thresholds,
        )
    blurred = blur_z >= settings.blur_fail_sigma or conc_z <= -settings.concentration_fail_sigma
    share_ok = math.isfinite(share) and share >= settings.blur_fail_fraction
    if blurred and share_ok and not dim_ok:
        return _blur_result(
            ctx,
            "fail",
            f"the star image blurred rather than dimmed: {summary}",
            merged,
            thresholds,
        )
    if moved_fail:
        return _blur_result(
            ctx,
            "fail",
            f"the light the aperture lost reappeared in the surrounding pixels ({moved:.0%} of "
            f"it, {moved_z:.1f} sigma): the image moved, the star did not dim; {summary}",
            merged,
            thresholds,
        )
    if (
        blur_z >= settings.blur_uncertain_sigma
        or conc_z <= -settings.concentration_uncertain_sigma
        or (math.isfinite(ring) and ring >= settings.ring_gain_fail and not dim_ok)
        or (
            moved_ok
            and moved >= settings.moved_uncertain_share
            and moved_z >= settings.moved_uncertain_sigma
        )
    ):
        return _blur_result(
            ctx, "uncertain", f"signs of image blurring: {summary}", merged, thresholds
        )
    if dim_ok:
        return _blur_result(
            ctx,
            "pass",
            f"star-shaped dimming with no sign of blurring: {summary}",
            merged,
            thresholds,
        )
    return _blur_result(
        ctx,
        "uncertain",
        f"the pixel data are too noisy to tell blurring from dimming: {summary}",
        merged,
        thresholds,
    )
