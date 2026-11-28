from __future__ import annotations

import numpy as np

from solo.config import SoloConfig
from solo.models import DetrendRecord, LightCurveRecord
from solo.stages.s2_detrend.base import detrend_lightcurve


def detrend_multiscale(
    lc: LightCurveRecord,
    cfg: SoloConfig,
    *,
    transit_mask: np.ndarray | None = None,
    iteration: int = 0,
    method: str | None = None,
) -> list[DetrendRecord]:
    if not cfg.detrend.multiscale:
        det = detrend_lightcurve(
            lc,
            cfg,
            transit_mask=transit_mask,
            window_d=cfg.detrend.biweight.window_d,
            band=None,
            iteration=iteration,
            method=method,
        )
        return [det]

    bands = cfg.detrend.scale_bands_h
    windows = cfg.detrend.scale_windows_d
    records: list[DetrendRecord] = []
    for band, window_d in zip(bands, windows, strict=True):
        det = detrend_lightcurve(
            lc,
            cfg,
            transit_mask=transit_mask,
            window_d=window_d,
            band=band,
            iteration=iteration,
            method=method,
        )
        records.append(det)
    return records


def band_index_for_duration(duration_h: float, cfg: SoloConfig) -> int:
    bands = cfg.detrend.scale_bands_h
    if not bands:
        raise ValueError("cfg.detrend.scale_bands_h is empty")
    if duration_h < bands[0][0]:
        return 0
    for i, (_lo, hi) in enumerate(bands):
        if duration_h < hi:
            return i
    return len(bands) - 1
