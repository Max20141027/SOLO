from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from solo.config import SoloConfig
from solo.models import DetrendRecord, EventRecord, LightCurveRecord
from solo.stages.s2_detrend.multiscale import band_index_for_duration, detrend_multiscale
from solo.stages.s3_search.events import peaks_to_events
from solo.stages.s3_search.matched_filter import find_peaks, run_matched_filter, to_uniform_grid
from solo.stages.s3_search.templates import Template, duration_grid_h, template_bank

_SECONDS_PER_DAY = 86400.0
_HOURS_PER_DAY = 24.0

_CONVERGENCE_T14_FRAC = 0.1

_DUPLICATE_T14_FRAC = 0.5


def _get_logger(name: str) -> Any:
    try:
        from solo.logging import get_logger
    except ImportError:
        return logging.getLogger(name)
    return get_logger(name)


log = _get_logger(__name__)


@dataclass
class IterationResult:
    events: list[EventRecord]
    detrends: list[DetrendRecord]
    n_iterations: int
    converged: bool
    history: list[dict[str, Any]] = field(default_factory=list)


def _templates_for_band(
    bank: list[Template],
    cfg: SoloConfig,
    band: tuple[float, float] | None,
    band_idx: int,
    multiscale: bool,
) -> list[Template]:
    del band
    if not multiscale:
        return bank
    return [t for t in bank if band_index_for_duration(t.duration_h, cfg) == band_idx]


def _search_all_bands(
    lc: LightCurveRecord,
    detrends: list[DetrendRecord],
    cfg: SoloConfig,
    *,
    run_id: str,
    iteration: int,
) -> list[EventRecord]:
    bank = template_bank(cfg)
    multiscale = cfg.detrend.multiscale
    cadence_d = lc.cadence_s / _SECONDS_PER_DAY
    events: list[EventRecord] = []
    for band_idx, det in enumerate(detrends):
        templates = _templates_for_band(bank, cfg, det.scale_band_h, band_idx, multiscale)
        if not templates:
            log.debug(f"iterate: band {det.scale_band_h} has no templates, skipping")
            continue
        grid = to_uniform_grid(lc.time, det.flux_flat, det.usable, cadence_d)
        if grid.n == 0 or not bool(grid.has_data.any()):
            continue
        responses = run_matched_filter(grid, templates, cfg)
        peaks = find_peaks(responses, grid, cfg)
        events.extend(
            peaks_to_events(
                peaks, lc, det, cfg, run_id=run_id, band=det.scale_band_h, iteration=iteration
            )
        )
    return events


def _band_of(event: EventRecord, bands: list[tuple[float, float]]) -> int | None:
    if event.scale_band_h is None:
        return None
    for index, band in enumerate(bands):
        if (
            abs(band[0] - event.scale_band_h[0]) < 1e-6
            and abs(band[1] - event.scale_band_h[1]) < 1e-6
        ):
            return index
    return None


def _shortest_in_band(cfg: SoloConfig, n_bands: int) -> list[float]:
    durations = duration_grid_h(cfg)
    out: list[float] = []
    for index in range(n_bands):
        inside = [float(d) for d in durations if band_index_for_duration(float(d), cfg) == index]
        out.append(min(inside) if inside else float("inf"))
    return out


def _longer_choice(events: list[EventRecord], cfg: SoloConfig) -> set[int]:
    bands = [(float(b[0]), float(b[1])) for b in cfg.detrend.scale_bands_h]
    if not cfg.search.prefer_longer or not cfg.detrend.multiscale or len(bands) < 2:
        return set()
    shortest = _shortest_in_band(cfg, len(bands))
    ratio = cfg.search.longer_depth_ratio
    index_of = {id(e): _band_of(e, bands) for e in events}
    chosen: set[int] = set()
    for event in sorted(events, key=lambda e: e.snr_emp, reverse=True):
        band = index_of[id(event)]
        if not event.above_threshold or band is None:
            continue
        current = event
        while band + 1 < len(bands):
            nxt = band + 1
            options = [
                other
                for other in events
                if index_of[id(other)] == nxt
                and other.above_threshold
                and other.template_family != "comet"
                and abs(other.t0 - current.t0) < 0.5 * other.duration_h / _HOURS_PER_DAY
                and other.depth_ppm >= ratio * current.depth_ppm
                and other.duration_h > shortest[nxt] * (1.0 + 1e-9)
            ]
            if not options:
                break
            current = max(options, key=lambda e: e.snr_emp)
            band = nxt
        if current is not event:
            chosen.add(id(current))
    return chosen


def _merge_duplicate_events(
    events: list[EventRecord], cfg: SoloConfig | None = None
) -> list[EventRecord]:
    preferred = _longer_choice(events, cfg) if cfg is not None else set()
    ordered = sorted(events, key=lambda e: (id(e) not in preferred, -e.snr_emp))
    kept: list[EventRecord] = []
    for e in ordered:
        is_dup = any(
            abs(e.t0 - k.t0)
            < _DUPLICATE_T14_FRAC * max(e.duration_h, k.duration_h) / _HOURS_PER_DAY
            for k in kept
        )
        if not is_dup:
            kept.append(e)
    return kept


def _rerank(events: list[EventRecord]) -> list[EventRecord]:
    ordered = sorted(events, key=lambda e: e.snr_emp, reverse=True)
    return [
        e.model_copy(
            update={"rank_in_star": rank, "event_id": f"{e.tic_id}-S{e.sector:03d}-{rank:02d}"}
        )
        for rank, e in enumerate(ordered, start=1)
    ]


def _masked_events(events: list[EventRecord], snr_mask: float) -> list[EventRecord]:
    return [e for e in events if e.snr_emp >= snr_mask]


def _same_masked_set(current: list[EventRecord], previous: list[EventRecord]) -> bool:
    if len(current) != len(previous):
        return False
    unmatched = list(previous)
    for e in current:
        tol = _CONVERGENCE_T14_FRAC * e.duration_h / _HOURS_PER_DAY
        match = next((p for p in unmatched if abs(e.t0 - p.t0) < tol), None)
        if match is None:
            return False
        unmatched.remove(match)
    return True


def _transit_mask(
    time: np.ndarray, events: list[EventRecord], halfwidth_factor: float
) -> np.ndarray:
    mask = np.zeros(time.shape, dtype=bool)
    for e in events:
        halfwidth_d = halfwidth_factor * e.duration_h / _HOURS_PER_DAY
        mask |= np.abs(time - e.t0) < halfwidth_d
    return mask


def search_with_iteration(
    lc: LightCurveRecord, cfg: SoloConfig, *, run_id: str = "", method: str | None = None
) -> IterationResult:
    n = int(lc.time.size)
    transit_mask = np.zeros(n, dtype=bool)
    prev_masked: list[EventRecord] = []
    history: list[dict[str, Any]] = []
    events: list[EventRecord] = []
    detrends: list[DetrendRecord] = []
    converged = False
    n_iterations = 0

    for it in range(cfg.detrend.iterate_max):
        n_iterations = it + 1
        detrends = detrend_multiscale(
            lc, cfg, transit_mask=transit_mask, iteration=it, method=method
        )
        raw_events = _search_all_bands(lc, detrends, cfg, run_id=run_id, iteration=it)
        events = _rerank(_merge_duplicate_events(raw_events, cfg))

        masked = _masked_events(events, cfg.detrend.iterate_snr_mask)
        history.append(
            {
                "iteration": it,
                "n_events": len(events),
                "n_masked": len(masked),
                "masked_t0s": [float(e.t0) for e in masked],
            }
        )
        log.info(
            f"iterate: TIC {lc.tic_id} S{lc.sector} iteration {it}: "
            f"{len(events)} events, {len(masked)} above the mask threshold"
        )

        if not masked:
            converged = True
            break
        if it > 0 and _same_masked_set(masked, prev_masked):
            converged = True
            break

        transit_mask = _transit_mask(lc.time, masked, cfg.detrend.mask_halfwidth_factor)
        prev_masked = masked

    return IterationResult(
        events=events,
        detrends=detrends,
        n_iterations=n_iterations,
        converged=converged,
        history=history,
    )
