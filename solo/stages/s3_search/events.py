from __future__ import annotations

import math
from dataclasses import dataclass

from solo.config import SoloConfig
from solo.models import DetrendRecord, EventRecord, Interval, LightCurveRecord
from solo.stages.s3_search.templates import HOURS_PER_DAY, Template


@dataclass(frozen=True)
class Peak:
    t0: float
    template: Template
    depth: float
    depth_err: float
    snr_white: float
    snr_emp: float
    coverage: float
    index: int
    above_threshold: bool


def _interval_distance_d(start: float, end: float, iv: Interval) -> float:
    return max(0.0, iv.start - end, start - iv.end)


def _nearest_h(start: float, end: float, intervals: list[Interval]) -> float | None:
    if not intervals:
        return None
    return HOURS_PER_DAY * min(_interval_distance_d(start, end, iv) for iv in intervals)


def peaks_to_events(
    peaks: list[Peak],
    lc: LightCurveRecord,
    det: DetrendRecord,
    cfg: SoloConfig,
    *,
    run_id: str = "",
    band: tuple[float, float] | None = None,
    iteration: int = 0,
) -> list[EventRecord]:
    scale_band = band if band is not None else det.scale_band_h
    events: list[EventRecord] = []
    for rank, pk in enumerate(peaks, start=1):
        tpl = pk.template
        half_d = 0.5 * tpl.duration_d
        support_lo, support_hi = tpl.support_d
        win_start, win_end = pk.t0 + support_lo, pk.t0 + support_hi
        nearest_gap_h = _nearest_h(win_start, win_end, lc.gaps)
        nearest_dump_h = _nearest_h(win_start, win_end, lc.dumps)
        gap_adjacent = nearest_gap_h is not None and nearest_gap_h <= 0.5 * tpl.duration_h
        coverage = min(max(float(pk.coverage), 0.0), 1.0)
        t0_err = half_d / math.sqrt(max(float(pk.snr_white), 1.0))
        events.append(
            EventRecord(
                event_id=f"{lc.tic_id}-S{lc.sector:03d}-{rank:02d}",
                tic_id=lc.tic_id,
                sector=lc.sector,
                run_id=run_id,
                t0=float(pk.t0),
                t0_err=float(t0_err),
                duration_h=float(tpl.duration_h),
                depth_ppm=float(pk.depth) * 1e6,
                depth_err_ppm=float(pk.depth_err) * 1e6,
                snr_white=float(pk.snr_white),
                snr_emp=float(pk.snr_emp),
                dlogl=0.5 * float(pk.snr_white) ** 2,
                template_family=tpl.family,  # type: ignore[arg-type]
                ingress_frac=float(tpl.ingress_frac),
                coverage_frac=coverage,
                partial=coverage < cfg.search.partial_coverage,
                gap_adjacent=gap_adjacent,
                nearest_gap_h=nearest_gap_h,
                nearest_dump_h=nearest_dump_h,
                rank_in_star=rank,
                scale_band_h=scale_band,
                detrend_iteration=iteration,
                above_threshold=bool(pk.above_threshold),
            )
        )
    return events
