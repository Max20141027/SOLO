from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from solo.config import SoloConfig
from solo.logging import get_logger
from solo.models import DetrendRecord, EventRecord, LightCurveRecord, TargetRecord

log = get_logger(__name__)

__all__ = ["VetContext", "detrend_for_event", "event_window_mask"]

HOURS_PER_DAY = 24.0
BAND_TOLERANCE_H = 1e-6


@dataclass
class VetContext:
    event: EventRecord
    lc: LightCurveRecord
    det: DetrendRecord
    target: TargetRecord
    cfg: SoloConfig
    star_events: list[EventRecord] = field(default_factory=list)
    detrends: list[DetrendRecord] = field(default_factory=list)


def _same_band(left: tuple[float, float] | None, right: tuple[float, float] | None) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return all(
        math.isclose(a, b, rel_tol=0.0, abs_tol=BAND_TOLERANCE_H)
        for a, b in zip(left, right, strict=True)
    )


def detrend_for_event(event: EventRecord, detrends: list[DetrendRecord]) -> DetrendRecord:
    if not detrends:
        raise ValueError("no detrend records supplied")
    matching = [det for det in detrends if _same_band(det.scale_band_h, event.scale_band_h)]
    if matching:
        best = matching[0]
        for det in matching[1:]:
            if det.iteration >= best.iteration:
                best = det
        return best
    fallback = detrends[-1]
    log.warning(
        "vetting.detrend_band_fallback",
        event_id=event.event_id,
        band=event.scale_band_h,
        used=fallback.scale_band_h,
        available=[det.scale_band_h for det in detrends],
    )
    return fallback


def event_window_mask(
    time: np.ndarray, event: EventRecord, half_width_durations: float
) -> np.ndarray:
    half_d = half_width_durations * event.duration_h / HOURS_PER_DAY
    return np.abs(time - event.t0) <= half_d
