from __future__ import annotations

import logging
from typing import Any, Protocol

import numpy as np

from solo.config import SoloConfig
from solo.models import DetrendRecord, Interval, LightCurveRecord

MAD_TO_SIGMA: float = 1.4826

RED_NOISE_TIMESCALE_H: float = 6.0

DEFAULT_MIN_POINTS_PER_BIN: int = 3

ParamValue = float | int | str | bool | None


def _get_logger(name: str) -> Any:
    try:
        from solo.logging import get_logger
    except ImportError:
        return logging.getLogger(name)
    return get_logger(name)


log = _get_logger(__name__)


class Detrender(Protocol):
    name: str

    def fit_trend(
        self,
        time: np.ndarray,
        flux: np.ndarray,
        flux_err: np.ndarray,
        usable: np.ndarray,
        *,
        window_d: float,
        segments: list[Interval],
    ) -> np.ndarray: ...

    def params(self) -> dict[str, ParamValue]: ...


def _robust_std(x: np.ndarray) -> float:
    if x.size == 0:
        return float("nan")
    return float(MAD_TO_SIGMA * np.median(np.abs(x - np.median(x))))


def _segment_ids(t: np.ndarray, segments: list[Interval]) -> np.ndarray:
    starts = np.asarray([s.start for s in segments], dtype=np.float64)
    ends = np.asarray([s.end for s in segments], dtype=np.float64)
    idx = np.clip(np.searchsorted(starts, t, side="right") - 1, 0, len(segments) - 1)
    inside = (t >= starts[idx]) & (t <= ends[idx])
    outside_id = -1 - np.arange(t.size, dtype=np.int64)
    return np.where(inside, idx, outside_id)


def _binned_means(
    time: np.ndarray,
    flux_flat: np.ndarray,
    usable: np.ndarray,
    timescale_h: float,
    min_points: int,
    segments: list[Interval] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if timescale_h <= 0:
        raise ValueError(f"timescale_h must be positive, got {timescale_h}")
    time = np.asarray(time, dtype=np.float64)
    flux_flat = np.asarray(flux_flat, dtype=np.float64)
    usable = np.asarray(usable, dtype=bool)
    if not time.shape == flux_flat.shape == usable.shape:
        raise ValueError("time, flux_flat and usable must have the same shape")
    width_d = timescale_h / 24.0
    m = usable & np.isfinite(flux_flat) & np.isfinite(time)
    t = time[m]
    f = flux_flat[m]
    if t.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
    order = np.argsort(t, kind="stable")
    t = t[order]
    f = f[order]
    gap_break = np.diff(t) > width_d
    if segments:
        seg_ids = _segment_ids(t, segments)
        seg_break = seg_ids[:-1] != seg_ids[1:]
        gap_break = gap_break | seg_break
    breaks = np.flatnonzero(gap_break) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.append(starts[1:], t.size)
    run_id = np.repeat(np.arange(starts.size), ends - starts)
    local_bin = np.floor((t - t[starts][run_id]) / width_d).astype(np.int64)
    n_bins_per_run = local_bin[ends - 1] + 1
    offsets = np.concatenate(([0], np.cumsum(n_bins_per_run)[:-1]))
    gbin = local_bin + offsets[run_id]
    counts = np.bincount(gbin)
    sums = np.bincount(gbin, weights=f)
    keep = counts >= max(int(min_points), 1)
    means = sums[keep] / counts[keep]
    return means.astype(np.float64), counts[keep].astype(np.int64)


def cdpp_ppm(
    time: np.ndarray,
    flux_flat: np.ndarray,
    usable: np.ndarray,
    timescale_h: float,
    *,
    min_points: int = DEFAULT_MIN_POINTS_PER_BIN,
    segments: list[Interval] | None = None,
) -> float:
    means, _ = _binned_means(time, flux_flat, usable, timescale_h, min_points, segments=segments)
    if means.size < 2:
        return float("nan")
    return _robust_std((means - 1.0) * 1e6)


def point_scatter_ppm(flux_flat: np.ndarray, usable: np.ndarray) -> float:
    flux_flat = np.asarray(flux_flat, dtype=np.float64)
    usable = np.asarray(usable, dtype=bool)
    if flux_flat.shape != usable.shape:
        raise ValueError("flux_flat and usable must have the same shape")
    m = usable & np.isfinite(flux_flat)
    if m.sum() < 2:
        return float("nan")
    return _robust_std((flux_flat[m] - 1.0) * 1e6)


def red_noise_beta(
    time: np.ndarray,
    flux_flat: np.ndarray,
    usable: np.ndarray,
    timescale_h: float,
    *,
    min_points: int = DEFAULT_MIN_POINTS_PER_BIN,
    segments: list[Interval] | None = None,
) -> float:
    means, counts = _binned_means(
        time, flux_flat, usable, timescale_h, min_points, segments=segments
    )
    if means.size < 2:
        return float("nan")
    sigma_binned = _robust_std((means - 1.0) * 1e6)
    sigma_point = point_scatter_ppm(flux_flat, usable)
    n_per_bin = float(np.median(counts))
    if not (np.isfinite(sigma_point) and sigma_point > 0 and n_per_bin > 0):
        return float("nan")
    expected = sigma_point / np.sqrt(n_per_bin)
    return float(max(1.0, sigma_binned / expected))


def detrend_lightcurve(
    lc: LightCurveRecord,
    cfg: SoloConfig,
    *,
    transit_mask: np.ndarray | None = None,
    window_d: float | None = None,
    band: tuple[float, float] | None = None,
    iteration: int = 0,
    method: str | None = None,
) -> DetrendRecord:
    from solo.stages.s2_detrend.biweight import get_detrender

    method_name = method or cfg.detrend.method
    detrender = get_detrender(cfg, method_name)
    n = int(lc.time.size)
    if transit_mask is None:
        mask = np.zeros(n, dtype=bool)
    else:
        mask = np.asarray(transit_mask, dtype=bool)
        if mask.shape != (n,):
            raise ValueError(f"transit_mask has shape {mask.shape}, expected ({n},)")
    if window_d is None:
        window_d = cfg.detrend.biweight.window_d
    if not (window_d > 0):
        raise ValueError(f"window_d must be positive, got {window_d}")

    fit = lc.usable & ~mask
    trend = np.asarray(
        detrender.fit_trend(
            lc.time, lc.flux, lc.flux_err, fit, window_d=float(window_d), segments=lc.segments
        ),
        dtype=np.float64,
    )
    if trend.shape != (n,):
        raise RuntimeError(f"{detrender.name}: trend has shape {trend.shape}, expected ({n},)")

    with np.errstate(divide="ignore", invalid="ignore"):
        flux_flat = lc.flux / trend
    flux_flat[~np.isfinite(trend)] = np.nan
    usable = lc.usable & np.isfinite(flux_flat)
    noise_mask = usable & ~mask

    cdpp: dict[str, float] = {}
    for ts in cfg.detrend.cdpp_timescales_h:
        value = cdpp_ppm(lc.time, flux_flat, noise_mask, float(ts), segments=lc.segments)
        if np.isfinite(value):
            cdpp[str(float(ts))] = value
    scatter = point_scatter_ppm(flux_flat, noise_mask)
    beta = red_noise_beta(
        lc.time, flux_flat, noise_mask, RED_NOISE_TIMESCALE_H, segments=lc.segments
    )

    params: dict[str, ParamValue] = {"method": method_name, "window_d": float(window_d)}
    params.update(detrender.params())

    fields = {
        "tic_id": lc.tic_id,
        "sector": lc.sector,
        "method": method_name,
        "window_d": float(window_d),
        "n_fit": int(fit.sum()),
        "n_usable": int(usable.sum()),
        "point_scatter_ppm": scatter,
        "red_noise_beta": beta,
    }
    if isinstance(log, logging.Logger):
        log.debug("detrended light curve %s", fields)
    else:
        log.debug("detrended light curve", **fields)

    return DetrendRecord(
        tic_id=lc.tic_id,
        sector=lc.sector,
        method=method_name,
        params=params,
        scale_band_h=band,
        iteration=iteration,
        trend=trend,
        flux_flat=flux_flat,
        usable=usable,
        transit_mask=mask,
        cdpp_ppm=cdpp,
        point_scatter_ppm=scatter,
        red_noise_beta=float(beta) if np.isfinite(beta) else None,
    )
