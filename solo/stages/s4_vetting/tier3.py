from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from solo.config import SoloConfig
from solo.logging import get_logger
from solo.models import EventRecord, LightCurveRecord, VettingResult
from solo.models.vetting import MetricValue, VettingStatus
from solo.stages.s4_vetting.context import VetContext

log = get_logger(__name__)

__all__ = ["TEST_NAME", "TIER", "OtherSector", "multi_sector"]

TEST_NAME = "multi_sector"
TIER = 3
HOURS_PER_DAY = 24.0
SECONDS_PER_DAY = 86400.0
MIN_PERIOD_DURATIONS = 3.0
MIN_COVERAGE_FRAC = 0.5
MAX_LISTED_ALIASES = 20
ALIAS_DECIMALS = 4


@dataclass
class OtherSector:
    sector: int
    lc: LightCurveRecord
    events: list[EventRecord]


@dataclass
class _SectorView:
    sector: int
    usable_time: np.ndarray
    cadence_d: float
    matching_times: np.ndarray
    span: tuple[float, float] | None


@dataclass
class _Search:
    primary: EventRecord
    views: list[_SectorView]
    span: tuple[float, float]
    duration_d: float
    tolerance_d: float
    max_period_d: float


def _compatible(primary: EventRecord, other: EventRecord, cfg: SoloConfig) -> bool:
    settings = cfg.vetting.multisector
    sigma = math.hypot(primary.depth_err_ppm, other.depth_err_ppm)
    depth_ok = abs(other.depth_ppm - primary.depth_ppm) <= settings.depth_sigma * sigma
    duration_ok = (
        abs(other.duration_h - primary.duration_h) <= settings.duration_frac * primary.duration_h
    )
    return bool(depth_ok and duration_ok)


def _view(
    sector: int,
    lc: LightCurveRecord,
    events: Sequence[EventRecord],
    primary: EventRecord,
    cfg: SoloConfig,
) -> _SectorView:
    time = np.asarray(lc.time, dtype=np.float64)
    usable = np.asarray(lc.usable, dtype=bool)
    matching = [e.t0 for e in events if e.above_threshold and _compatible(primary, e, cfg)]
    return _SectorView(
        sector=sector,
        usable_time=np.sort(time[usable]) if time.size else np.empty(0),
        cadence_d=max(float(lc.cadence_s), 1.0) / SECONDS_PER_DAY,
        matching_times=np.sort(np.array(matching, dtype=np.float64)),
        span=(float(time[0]), float(time[-1])) if time.size else None,
    )


def _match_tolerance_d(event: EventRecord, cfg: SoloConfig) -> float:
    return max(
        cfg.recovery.min_match_tolerance_d,
        cfg.recovery.match_tolerance_durations * event.duration_h / HOURS_PER_DAY,
    )


def _nearest_distance(sorted_times: np.ndarray, probe: np.ndarray) -> np.ndarray:
    if sorted_times.size == 0:
        return np.full(probe.shape, np.inf)
    upper = np.searchsorted(sorted_times, probe)
    below = sorted_times[np.clip(upper - 1, 0, sorted_times.size - 1)]
    above = sorted_times[np.clip(upper, 0, sorted_times.size - 1)]
    return np.minimum(np.abs(probe - below), np.abs(probe - above))


def _alias_is_consistent(search: _Search, period: float, matched_k: int) -> bool:
    t_ref = search.primary.t0
    k_lo = math.ceil((search.span[0] - t_ref) / period)
    k_hi = math.floor((search.span[1] - t_ref) / period)
    k = np.arange(k_lo, k_hi + 1)
    k = k[(k != 0) & (k != matched_k)]
    if k.size == 0:
        return True
    predicted = t_ref + k * period
    half = 0.5 * search.duration_d
    for view in search.views:
        if view.usable_time.size == 0:
            continue
        inside = np.searchsorted(view.usable_time, predicted + half, side="right")
        inside = inside - np.searchsorted(view.usable_time, predicted - half, side="left")
        expected = max(search.duration_d / view.cadence_d, 1.0)
        observed = inside >= MIN_COVERAGE_FRAC * expected
        if observed.any():
            distance = _nearest_distance(view.matching_times, predicted[observed])
            if np.any(distance > search.tolerance_d):
                return False
    return True


def _allowed_aliases(search: _Search, partner: EventRecord) -> list[float]:
    dt = partner.t0 - search.primary.t0
    gap = abs(dt)
    if not (gap > 0.0 and search.duration_d > 0.0):
        return []
    n_min = max(1, math.ceil(gap / search.max_period_d))
    n_max = math.floor(gap / (MIN_PERIOD_DURATIONS * search.duration_d))
    sign = 1 if dt > 0 else -1
    return [
        gap / n for n in range(n_min, n_max + 1) if _alias_is_consistent(search, gap / n, sign * n)
    ]


def _result(
    ctx: VetContext,
    status: VettingStatus,
    note: str,
    metrics: dict[str, MetricValue] | None = None,
) -> VettingResult:
    settings = ctx.cfg.vetting.multisector
    return VettingResult(
        event_id=ctx.event.event_id,
        tic_id=ctx.event.tic_id,
        sector=ctx.event.sector,
        tier=TIER,
        test=TEST_NAME,
        status=status,
        metrics=metrics or {},
        thresholds={
            "depth_sigma": settings.depth_sigma,
            "duration_frac": settings.duration_frac,
            "max_period_d": settings.max_period_d,
            "min_period_durations": MIN_PERIOD_DURATIONS,
            "min_coverage_frac": MIN_COVERAGE_FRAC,
        },
        note=note,
    )


def multi_sector(ctx: VetContext, others: Sequence[OtherSector]) -> VettingResult:
    event = ctx.event
    cfg = ctx.cfg
    pool = [o for o in others if o.sector != event.sector]
    if not pool:
        return _result(ctx, "not_run", "no other sector data")
    if not any(o.lc.time.size and bool(np.any(o.lc.usable)) for o in pool):
        return _result(ctx, "not_run", "no usable cadences in the other sectors")
    own_events = [e for e in ctx.star_events if e.event_id != event.event_id]
    own_events.append(event)
    views = [_view(event.sector, ctx.lc, own_events, event, cfg)]
    views.extend(_view(o.sector, o.lc, o.events, event, cfg) for o in pool)
    spans = [v.span for v in views if v.span is not None]
    metrics: dict[str, MetricValue] = {"n_other_sectors": len(pool)}
    pairs = sorted(
        (
            (o.sector, e)
            for o in pool
            for e in o.events
            if e.above_threshold and _compatible(event, e, cfg)
        ),
        key=lambda pair: abs(pair[1].t0 - event.t0),
    )
    if not pairs:
        metrics.update({"n_matches": 0, "n_aliases_allowed": 0})
        return _result(ctx, "pass", "no matching event in other sectors", metrics)
    search = _Search(
        primary=event,
        views=views,
        span=(min(s[0] for s in spans), max(s[1] for s in spans)),
        duration_d=event.duration_h / HOURS_PER_DAY,
        tolerance_d=_match_tolerance_d(event, cfg),
        max_period_d=cfg.vetting.multisector.max_period_d,
    )
    aliases: dict[float, float] = {}
    for _, partner in pairs:
        for period in _allowed_aliases(search, partner):
            aliases.setdefault(round(period, ALIAS_DECIMALS), period)
    ordered = sorted(aliases.values())
    log.debug(
        "vetting.multi_sector",
        event_id=event.event_id,
        n_matches=len(pairs),
        n_aliases=len(ordered),
    )
    sectors = ",".join(str(s) for s in sorted({sector for sector, _ in pairs}))
    metrics.update(
        {
            "n_matches": len(pairs),
            "matched_sectors": sectors,
            "match_dt_d": float(pairs[0][1].t0 - event.t0),
            "n_aliases_allowed": len(ordered),
            "min_alias_period_d": ordered[0] if ordered else None,
            "max_alias_period_d": ordered[-1] if ordered else None,
            "aliases_d": ",".join(f"{p:.4f}" for p in ordered[:MAX_LISTED_ALIASES]),
        }
    )
    if not ordered:
        return _result(
            ctx,
            "uncertain",
            "matching event found but every period alias is excluded by observed data without a "
            "repeat, so the sectors are inconsistent with one periodic signal",
            metrics,
        )
    return _result(
        ctx,
        "pass",
        f"{len(pairs)} matching event(s) in sector(s) {sectors}; {len(ordered)} period "
        f"alias(es) allowed between {ordered[0]:.4f} and {ordered[-1]:.4f} d",
        metrics,
    )
