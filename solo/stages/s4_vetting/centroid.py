from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import special, stats

from solo.config import SoloConfig
from solo.data.tpf import TpfData
from solo.logging import get_logger
from solo.models import EventRecord

log = get_logger(__name__)

__all__ = [
    "CentroidShift",
    "centroid_metrics",
    "centroid_shift",
    "difference_centroid",
    "difference_image",
    "flux_weighted_centroid",
    "sky_offsets",
    "target_pixel",
    "transit_masks",
]

HOURS_PER_DAY = 24.0
MAD_TO_SIGMA = 1.4826
ARCSEC_PER_DEG = 3600.0
SIGMA_FLOOR = 1e-9
MIN_OUT_INNER_DURATIONS = 0.5
MIN_APERTURE_FINITE_FRACTION = 0.5
MIN_APERTURE_PIXELS = 2
MIN_BASELINE_BLOCKS = 4
MIN_SIDE_BLOCKS = 1
TRIM_FRACTION = 0.2
GAP_THRESHOLD_D = 0.5
EDGE_MARGIN_D = 1.0
EXCLUDE_HALF_DURATIONS = 1.0
LOG_TWO = math.log(2.0)
NAN = float("nan")

REASON_NO_APERTURE = "no_aperture"
REASON_FEW_CADENCES = "few_cadences"
REASON_NEAR_EDGE = "near_data_edge"
REASON_BASELINE = "baseline_coverage"
REASON_NO_PEAK = "no_difference_peak"
REASON_FEW_PIXELS = "few_pixels"


@dataclass(frozen=True)
class CentroidShift:
    dx: float
    dy: float
    shift_px: float
    sigma_x: float
    sigma_y: float
    shift_sigma: float
    n_in: int
    n_out: int
    shift_sigma_white: float = NAN
    n_blocks: int = 0
    n_blocks_before: int = 0
    n_blocks_after: int = 0
    dof: float = NAN


@dataclass(frozen=True)
class _Baseline:
    segments: tuple[np.ndarray, ...]
    n_before: int
    n_after: int


def _as_cube(flux: np.ndarray) -> np.ndarray:
    cube = np.asarray(flux, dtype=np.float64)
    if cube.ndim == 2:
        cube = cube[np.newaxis]
    if cube.ndim != 3:
        raise ValueError(f"flux must have shape (n, ny, nx), got {cube.shape}")
    return cube


def flux_weighted_centroid(flux: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cube = _as_cube(flux)
    selected = np.asarray(mask, dtype=bool)
    if selected.shape != cube.shape[1:]:
        raise ValueError(f"mask shape {selected.shape} does not match stamp {cube.shape[1:]}")
    ny, nx = selected.shape
    cols, rows = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64))
    values = cube[:, selected]
    total = values.sum(axis=1)
    bad = ~np.all(np.isfinite(values), axis=1) | ~(total > 0.0)
    safe_total = np.where(bad, 1.0, total)
    safe_values = np.where(bad[:, np.newaxis], 0.0, values)
    xc = safe_values @ cols[selected] / safe_total
    yc = safe_values @ rows[selected] / safe_total
    xc[bad] = np.nan
    yc[bad] = np.nan
    return xc, yc


def transit_masks(
    time: np.ndarray,
    quality: np.ndarray,
    t0: float,
    duration_h: float,
    *,
    out_inner_durations: float = 1.0,
    out_outer_durations: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    if not duration_h > 0.0:
        raise ValueError(f"duration_h must be positive, got {duration_h}")
    if out_inner_durations < MIN_OUT_INNER_DURATIONS or out_outer_durations <= out_inner_durations:
        raise ValueError(
            "out-of-transit window must satisfy 0.5 <= out_inner_durations < out_outer_durations"
        )
    t = np.asarray(time, dtype=np.float64)
    q = np.asarray(quality)
    if t.shape != q.shape:
        raise ValueError("time and quality must have the same shape")
    good = np.isfinite(t) & (q == 0)
    duration_d = duration_h / HOURS_PER_DAY
    with np.errstate(invalid="ignore"):
        offset = np.abs(t - t0)
        inside = good & (offset <= 0.5 * duration_d)
        outside = good & (offset >= out_inner_durations * duration_d)
        outside &= offset <= out_outer_durations * duration_d
    return inside, outside


def _exclusion_mask(time: np.ndarray, exclude: Sequence[EventRecord]) -> np.ndarray:
    mask = np.zeros(time.shape, dtype=bool)
    for other in exclude:
        half_d = EXCLUDE_HALF_DURATIONS * other.duration_h / HOURS_PER_DAY
        with np.errstate(invalid="ignore"):
            mask |= np.abs(time - other.t0) <= half_d
    return mask


def _robust_sigma(values: np.ndarray) -> float:
    median = float(np.median(values))
    return MAD_TO_SIGMA * float(np.median(np.abs(values - median)))


def _trimmed_mean(values: np.ndarray) -> float:
    n = int(values.size)
    trim = max(1, int(TRIM_FRACTION * n)) if n >= 3 else 0
    ordered = np.sort(values)
    return float(ordered[trim : n - trim].mean())


def _equivalent_sigma(log_p: float) -> float:
    if math.isnan(log_p):
        return NAN
    if log_p == -math.inf:
        return math.inf
    return float(-special.ndtri_exp(min(log_p, 0.0) - LOG_TWO))


def _side_blocks(side: np.ndarray, size: int) -> list[np.ndarray]:
    if side.size < size:
        return []
    count = max(1, round(side.size / size))
    length = side.size // count
    return [side[k * length : (k + 1) * length] for k in range(count)]


def _baseline_blocks(in_index: np.ndarray, out_index: np.ndarray, size: int) -> _Baseline:
    before = out_index[out_index < in_index[0]][::-1]
    after = out_index[out_index > in_index[-1]]
    blocks_before = [np.sort(block) for block in _side_blocks(before, size)]
    blocks_after = _side_blocks(after, size)
    return _Baseline(tuple(blocks_before + blocks_after), len(blocks_before), len(blocks_after))


def _linear_prediction(
    block_times: np.ndarray, block_values: np.ndarray, t_in: float
) -> tuple[np.ndarray, np.ndarray, float, int]:
    count = int(block_times.size)
    centre = float(block_times.mean())
    design = np.column_stack([np.ones(count), block_times - centre])
    gram_inverse = np.linalg.pinv(design.T @ design)
    coefficients = gram_inverse @ design.T @ block_values
    point = np.array([1.0, t_in - centre])
    leverage = float(point @ gram_inverse @ point)
    residual = block_values - design @ coefficients
    return point @ coefficients, residual, leverage, count - 2


def _block_times(abscissa: np.ndarray, baseline: _Baseline) -> np.ndarray:
    return np.array([float(abscissa[segment].mean()) for segment in baseline.segments])


def _empty_shift(n_in: int, n_out: int) -> CentroidShift:
    return CentroidShift(NAN, NAN, NAN, NAN, NAN, NAN, n_in, n_out)


def centroid_shift(
    xc: np.ndarray,
    yc: np.ndarray,
    in_mask: np.ndarray,
    out_mask: np.ndarray,
    *,
    time: np.ndarray | None = None,
) -> CentroidShift:
    x = np.asarray(xc, dtype=np.float64)
    y = np.asarray(yc, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    in_index = np.flatnonzero(np.asarray(in_mask, dtype=bool) & valid)
    out_index = np.flatnonzero(np.asarray(out_mask, dtype=bool) & valid)
    n_in, n_out = int(in_index.size), int(out_index.size)
    if n_in == 0 or n_out == 0:
        return _empty_shift(n_in, n_out)
    abscissa = np.arange(x.size, dtype=np.float64) if time is None else np.asarray(time, float)
    in_x, in_y = _trimmed_mean(x[in_index]), _trimmed_mean(y[in_index])
    white_scale = math.sqrt(1.0 / n_in + 1.0 / n_out)
    white_x = max(_robust_sigma(x[out_index]), SIGMA_FLOOR) * white_scale
    white_y = max(_robust_sigma(y[out_index]), SIGMA_FLOOR) * white_scale
    dx_white = in_x - _trimmed_mean(x[out_index])
    dy_white = in_y - _trimmed_mean(y[out_index])
    radius_sq = (dx_white / white_x) ** 2 + (dy_white / white_y) ** 2
    sigma_white = _equivalent_sigma(-0.5 * radius_sq)
    baseline = _baseline_blocks(in_index, out_index, n_in)
    count = len(baseline.segments)
    if count < MIN_BASELINE_BLOCKS:
        return CentroidShift(
            dx=dx_white,
            dy=dy_white,
            shift_px=float(np.hypot(dx_white, dy_white)),
            sigma_x=white_x,
            sigma_y=white_y,
            shift_sigma=sigma_white,
            n_in=n_in,
            n_out=n_out,
            shift_sigma_white=sigma_white,
            n_blocks=count,
            n_blocks_before=baseline.n_before,
            n_blocks_after=baseline.n_after,
            dof=NAN,
        )
    block_values = np.column_stack(
        [
            [_trimmed_mean(x[segment]) for segment in baseline.segments],
            [_trimmed_mean(y[segment]) for segment in baseline.segments],
        ]
    )
    predicted, residual, leverage, dof = _linear_prediction(
        _block_times(abscissa, baseline), block_values, float(abscissa[in_index].mean())
    )
    dx = in_x - float(predicted[0])
    dy = in_y - float(predicted[1])
    scatter = residual.T @ residual / dof
    scatter[0, 0] = max(scatter[0, 0], SIGMA_FLOOR**2)
    scatter[1, 1] = max(scatter[1, 1], SIGMA_FLOOR**2)
    inflation = 1.0 + leverage
    sigma_x = math.sqrt(scatter[0, 0] * inflation)
    sigma_y = math.sqrt(scatter[1, 1] * inflation)
    delta = np.array([dx, dy])
    try:
        hotelling = float(delta @ np.linalg.solve(scatter, delta)) / inflation
    except np.linalg.LinAlgError:
        hotelling = (dx / sigma_x) ** 2 + (dy / sigma_y) ** 2
    f_value = hotelling * (dof - 1) / (2.0 * dof)
    log_p = float(stats.f.logsf(f_value, 2, dof - 1))
    significance = (
        _equivalent_sigma(log_p) if math.isfinite(log_p) else math.sqrt(max(hotelling, 0.0))
    )
    return CentroidShift(
        dx=dx,
        dy=dy,
        shift_px=float(np.hypot(dx, dy)),
        sigma_x=sigma_x,
        sigma_y=sigma_y,
        shift_sigma=significance,
        n_in=n_in,
        n_out=n_out,
        shift_sigma_white=sigma_white,
        n_blocks=count,
        n_blocks_before=baseline.n_before,
        n_blocks_after=baseline.n_after,
        dof=float(dof),
    )


def _masked_mean(cube: np.ndarray, mask: np.ndarray) -> np.ndarray:
    selected = cube[np.asarray(mask, dtype=bool)]
    finite = np.isfinite(selected)
    count = finite.sum(axis=0)
    total = np.where(finite, selected, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def difference_image(
    flux: np.ndarray, in_mask: np.ndarray, out_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cube = _as_cube(flux)
    in_mean = _masked_mean(cube, in_mask)
    out_mean = _masked_mean(cube, out_mask)
    return out_mean - in_mean, out_mean, in_mean


def difference_centroid(
    diff: np.ndarray,
    *,
    half_window: int = 1,
    noise: float | np.ndarray | None = None,
) -> tuple[float, float, float]:
    image = np.asarray(diff, dtype=np.float64)
    if image.ndim != 2:
        raise ValueError(f"difference image must be 2-D, got shape {image.shape}")
    finite = np.isfinite(image)
    nan = float("nan")
    if not finite.any():
        return nan, nan, nan
    iy, ix = np.unravel_index(int(np.argmax(np.where(finite, image, -np.inf))), image.shape)
    peak = float(image[iy, ix])
    if not peak > 0.0:
        return nan, nan, nan
    y0, y1 = max(int(iy) - half_window, 0), min(int(iy) + half_window + 1, image.shape[0])
    x0, x1 = max(int(ix) - half_window, 0), min(int(ix) + half_window + 1, image.shape[1])
    box = image[y0:y1, x0:x1]
    weights = np.where(np.isfinite(box) & (box > 0.0), box, 0.0)
    rows, cols = np.indices(box.shape)
    total = float(weights.sum())
    col = float(x0 + (weights * cols).sum() / total)
    row = float(y0 + (weights * rows).sum() / total)
    if noise is None:
        sigma = _robust_sigma(image[finite])
    elif isinstance(noise, np.ndarray) and noise.shape == image.shape:
        sigma = float(noise[iy, ix])
    else:
        sigma = float(np.asarray(noise, dtype=np.float64))
    return col, row, peak / max(sigma, SIGMA_FLOOR)


def target_pixel(tpf: TpfData) -> tuple[float, float]:
    pixel = np.asarray(
        tpf.wcs.wcs_world2pix(np.array([[tpf.ra_deg, tpf.dec_deg]], dtype=np.float64), 0)
    )
    return float(pixel[0, 0]), float(pixel[0, 1])


def _separation_arcsec(
    ra0_deg: float, dec0_deg: float, ra_deg: np.ndarray, dec_deg: np.ndarray
) -> np.ndarray:
    ra0, dec0 = np.radians(ra0_deg), np.radians(dec0_deg)
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    a = np.sin((dec - dec0) / 2.0) ** 2 + np.cos(dec0) * np.cos(dec) * np.sin((ra - ra0) / 2.0) ** 2
    return np.degrees(2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))) * ARCSEC_PER_DEG


def sky_offsets(
    col: float, row: float, tpf: TpfData, sources: pd.DataFrame | None
) -> dict[str, float | int | None]:
    if not (np.isfinite(col) and np.isfinite(row)):
        raise ValueError("col and row must be finite")
    target_col, target_row = target_pixel(tpf)
    sky = np.asarray(tpf.wcs.wcs_pix2world(np.array([[col, row]], dtype=np.float64), 0))
    ra, dec = float(sky[0, 0]), float(sky[0, 1])
    offset_col = float(col) - target_col
    offset_row = float(row) - target_row
    offset_arcsec = float(
        _separation_arcsec(tpf.ra_deg, tpf.dec_deg, np.array([ra]), np.array([dec]))[0]
    )
    out: dict[str, float | int | None] = {
        "col": float(col),
        "row": float(row),
        "ra_deg": ra,
        "dec_deg": dec,
        "target_col": target_col,
        "target_row": target_row,
        "offset_col_px": offset_col,
        "offset_row_px": offset_row,
        "offset_px": float(np.hypot(offset_col, offset_row)),
        "offset_arcsec": offset_arcsec,
        "nearest_source_index": None,
        "nearest_source_id": None,
        "nearest_source_sep_arcsec": None,
    }
    if sources is None or len(sources) == 0 or not {"ra", "dec"} <= set(sources.columns):
        return out
    source_ra = pd.to_numeric(sources["ra"], errors="coerce").to_numpy(dtype=np.float64)
    source_dec = pd.to_numeric(sources["dec"], errors="coerce").to_numpy(dtype=np.float64)
    usable = np.flatnonzero(np.isfinite(source_ra) & np.isfinite(source_dec))
    if usable.size == 0:
        return out
    separation = _separation_arcsec(ra, dec, source_ra[usable], source_dec[usable])
    best = int(usable[int(np.argmin(separation))])
    out["nearest_source_index"] = best
    out["nearest_source_sep_arcsec"] = float(separation.min())
    if "source_id" in sources.columns:
        identifier = sources["source_id"].iloc[best]
        if pd.notna(identifier):
            out["nearest_source_id"] = int(identifier)
    return out


def _nanmean_rows(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    count = finite.sum(axis=0)
    total = np.where(finite, values, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _pixel_white_sigma(cube: np.ndarray, baseline: _Baseline) -> np.ndarray:
    steps = [np.diff(cube[segment], axis=0) for segment in baseline.segments if segment.size > 1]
    if not steps:
        return np.zeros(cube.shape[1:])
    joined = np.concatenate(steps, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(joined, axis=0)
        mad = np.nanmedian(np.abs(joined - median), axis=0)
    return np.where(np.isfinite(mad), MAD_TO_SIGMA * mad / math.sqrt(2.0), np.nan)


def _pixel_difference(
    cube: np.ndarray, in_index: np.ndarray, baseline: _Baseline, abscissa: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    shape = cube.shape[1:]
    count = len(baseline.segments)
    block_means = np.stack([_nanmean_rows(cube[segment]) for segment in baseline.segments])
    in_mean = _nanmean_rows(cube[in_index])
    predicted, residual, leverage, dof = _linear_prediction(
        _block_times(abscissa, baseline),
        block_means.reshape(count, -1),
        float(abscissa[in_index].mean()),
    )
    n_in = int(in_index.size)
    floor = _pixel_white_sigma(cube, baseline) * math.sqrt((1.0 + 1.0 / count) / n_in)
    scatter = np.sqrt((residual**2).sum(axis=0) / dof * (1.0 + leverage)).reshape(shape)
    noise = np.where(np.isfinite(scatter), np.fmax(scatter, floor), np.nan)
    return predicted.reshape(shape) - in_mean, noise


def _usable_aperture(tpf: TpfData) -> np.ndarray:
    good = (tpf.quality == 0) & np.isfinite(tpf.time)
    if not good.any():
        return np.zeros(tpf.aperture.shape, dtype=bool)
    finite_fraction = np.isfinite(tpf.flux[good]).mean(axis=0)
    return np.asarray(tpf.aperture, dtype=bool) & (finite_fraction >= MIN_APERTURE_FINITE_FRACTION)


def _data_edge_distance(usable_time: np.ndarray, first: float, last: float) -> float:
    if usable_time.size == 0:
        return 0.0
    breaks = np.flatnonzero(np.diff(usable_time) > GAP_THRESHOLD_D)
    starts = np.concatenate([[usable_time[0]], usable_time[breaks + 1]])
    ends = np.concatenate([usable_time[breaks], [usable_time[-1]]])
    k_first = int(np.searchsorted(starts, first, side="right")) - 1
    k_last = int(np.searchsorted(starts, last, side="right")) - 1
    if k_first != k_last or k_first < 0:
        return 0.0
    return float(min(first - starts[k_first], ends[k_first] - last))


def _expected_in_cadences(usable_time: np.ndarray, duration_h: float) -> float:
    if usable_time.size < 2:
        return NAN
    cadence_d = float(np.median(np.diff(usable_time)))
    if not cadence_d > 0.0:
        return NAN
    return duration_h / HOURS_PER_DAY / cadence_d


def _insufficient(
    reason: str, n_in: int, n_out: int, **extra: float | int
) -> dict[str, float | int | bool | str | None]:
    out: dict[str, float | int | bool | str | None] = {
        "insufficient_data": True,
        "insufficient_reason": reason,
        "n_in": n_in,
        "n_out": n_out,
    }
    out.update(extra)
    return out


def centroid_metrics(
    tpf: TpfData,
    event: EventRecord,
    cfg: SoloConfig,
    sources: pd.DataFrame | None = None,
    *,
    exclude: Sequence[EventRecord] | None = None,
) -> dict[str, float | int | bool | str | None]:
    settings = cfg.vetting.centroid
    time = np.asarray(tpf.time, dtype=np.float64)
    in_mask, out_mask = transit_masks(time, tpf.quality, event.t0, event.duration_h)
    if exclude:
        out_mask = out_mask & ~_exclusion_mask(time, exclude)
    aperture = _usable_aperture(tpf)
    n_pixels = int(aperture.sum())
    if n_pixels == 0:
        return _insufficient(REASON_NO_APERTURE, 0, 0)
    xc, yc = flux_weighted_centroid(tpf.flux, aperture)
    valid = np.isfinite(xc) & np.isfinite(yc)
    in_use = in_mask & valid
    out_use = out_mask & valid
    n_in, n_out = int(in_use.sum()), int(out_use.sum())
    if n_in < settings.min_in_cadences or n_out < settings.min_out_cadences:
        return _insufficient(REASON_FEW_CADENCES, n_in, n_out)
    in_index = np.flatnonzero(in_use)
    out_index = np.flatnonzero(out_use)
    usable_time = time[valid & (np.asarray(tpf.quality) == 0) & np.isfinite(time)]
    edge_distance = _data_edge_distance(
        usable_time, float(time[in_index[0]]), float(time[in_index[-1]])
    )
    baseline = _baseline_blocks(in_index, out_index, n_in)
    diagnostics: dict[str, float | int] = {
        "gap_distance_d": edge_distance,
        "n_blocks": len(baseline.segments),
        "n_blocks_before": baseline.n_before,
        "n_blocks_after": baseline.n_after,
    }
    if edge_distance < EDGE_MARGIN_D:
        return _insufficient(REASON_NEAR_EDGE, n_in, n_out, **diagnostics)
    if (
        len(baseline.segments) < MIN_BASELINE_BLOCKS
        or min(baseline.n_before, baseline.n_after) < MIN_SIDE_BLOCKS
    ):
        return _insufficient(REASON_BASELINE, n_in, n_out, **diagnostics)
    diff, pixel_noise = _pixel_difference(_as_cube(tpf.flux), in_index, baseline, time)
    col, row, peak_snr = difference_centroid(diff, noise=pixel_noise)
    if not (np.isfinite(col) and np.isfinite(row) and np.isfinite(peak_snr)):
        return _insufficient(REASON_NO_PEAK, n_in, n_out, **diagnostics)
    offsets = sky_offsets(col, row, tpf, sources)
    offset_px = float(offsets["offset_px"] or 0.0)
    offset_arcsec = float(offsets["offset_arcsec"] or 0.0)
    expected = _expected_in_cadences(usable_time, event.duration_h)
    out_metrics: dict[str, float | int | bool | str | None] = {
        "n_in": n_in,
        "n_out": n_out,
        "shift_px": NAN,
        "shift_sigma": NAN,
        "dx_px": NAN,
        "dy_px": NAN,
        "diff_col": col,
        "diff_row": row,
        "diff_peak_snr": float(peak_snr),
        "diff_offset_px": offset_px,
        "diff_offset_arcsec": offset_arcsec,
        "nearest_source_id": offsets["nearest_source_id"],
        "nearest_source_sep_arcsec": offsets["nearest_source_sep_arcsec"],
        "diff_matches_target": bool(offset_px <= settings.diff_offset_px_fail),
        "aperture_n_pixels": n_pixels,
        "shift_sigma_white": NAN,
        "shift_dof": NAN,
        "n_in_expected": expected,
        "in_coverage_frac": min(n_in / expected, 1.0) if expected > 0.0 else NAN,
    }
    out_metrics.update(diagnostics)
    if n_pixels < MIN_APERTURE_PIXELS:
        out_metrics["shift_unavailable_reason"] = REASON_FEW_PIXELS
        return out_metrics
    shift = centroid_shift(xc, yc, in_use, out_use, time=time)
    out_metrics.update(
        {
            "shift_px": shift.shift_px,
            "shift_sigma": shift.shift_sigma,
            "dx_px": shift.dx,
            "dy_px": shift.dy,
            "shift_sigma_white": shift.shift_sigma_white,
            "shift_dof": shift.dof,
        }
    )
    return out_metrics
