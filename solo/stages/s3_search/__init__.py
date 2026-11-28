from __future__ import annotations

import logging
from typing import Any

from solo.config import SoloConfig
from solo.models import DetrendRecord, EventRecord, LightCurveRecord
from solo.stages.s3_search.events import Peak, peaks_to_events
from solo.stages.s3_search.matched_filter import (
    GridData,
    TemplateResponse,
    correlate,
    find_peaks,
    local_noise,
    run_matched_filter,
    to_uniform_grid,
)
from solo.stages.s3_search.shapes import attach_level1, fit_shapes
from solo.stages.s3_search.templates import (
    Template,
    comet_template,
    duration_grid_h,
    template_bank,
    template_from_event,
)

__all__ = [
    "GridData",
    "Peak",
    "Template",
    "TemplateResponse",
    "attach_level1",
    "comet_template",
    "correlate",
    "duration_grid_h",
    "find_peaks",
    "fit_shapes",
    "local_noise",
    "peaks_to_events",
    "run_matched_filter",
    "search_lightcurve",
    "template_bank",
    "template_from_event",
    "to_uniform_grid",
]

SECONDS_PER_DAY = 86400.0


def _get_logger(name: str) -> Any:
    try:
        from solo.logging import get_logger
    except ImportError:
        return logging.getLogger(name)
    return get_logger(name)


log = _get_logger(__name__)


def search_lightcurve(
    lc: LightCurveRecord, det: DetrendRecord, cfg: SoloConfig, *, run_id: str = ""
) -> list[EventRecord]:
    if (lc.tic_id, lc.sector) != (det.tic_id, det.sector):
        raise ValueError(
            f"light curve TIC {lc.tic_id} S{lc.sector} does not match detrend record "
            f"TIC {det.tic_id} S{det.sector}"
        )
    if det.flux_flat.shape != lc.time.shape or det.usable.shape != lc.time.shape:
        raise ValueError("detrend record arrays must match the light-curve cadence grid")
    cadence_d = lc.cadence_s / SECONDS_PER_DAY
    grid = to_uniform_grid(lc.time, det.flux_flat, det.usable, cadence_d)
    if grid.n == 0 or not bool(grid.has_data.any()):
        log.warning(f"TIC {lc.tic_id} S{lc.sector}: no usable cadences, skipping the search")
        return []
    bank = template_bank(cfg)
    responses = run_matched_filter(grid, bank, cfg)
    peaks = find_peaks(responses, grid, cfg)
    events = peaks_to_events(
        peaks, lc, det, cfg, run_id=run_id, band=det.scale_band_h, iteration=det.iteration
    )
    n_above = sum(1 for e in events if e.above_threshold)
    log.info(
        f"TIC {lc.tic_id} S{lc.sector}: {len(bank)} templates on {int(grid.has_data.sum())} "
        f"cadences -> {len(events)} peaks, {n_above} above threshold"
    )
    return events
