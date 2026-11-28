from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter

from solo.config import BlurVetConfig, SoloConfig
from solo.data.tpf import TpfData
from solo.logging import get_logger
from solo.models import EventRecord
from solo.stages.s4_vetting.centroid import (
    EDGE_MARGIN_D,
    MIN_BASELINE_BLOCKS,
    MIN_SIDE_BLOCKS,
    REASON_BASELINE,
    REASON_FEW_CADENCES,
    REASON_NEAR_EDGE,
    REASON_NO_APERTURE,
    _as_cube,
    _baseline_blocks,
    _data_edge_distance,
    _exclusion_mask,
    _linear_prediction,
    _nanmean_rows,
    _pixel_difference,
    _usable_aperture,
    target_pixel,
    transit_masks,
)

log = get_logger(__name__)

__all__ = ["BlurMetrics", "blur_metrics", "concentration_series"]

HOURS_PER_DAY = 24.0
PPM = 1.0e6
MAD_TO_SIGMA = 1.4826
NAN = float("nan")
MIN_SKY_PIXELS = 5
MIN_FIT_PIXELS = 9
SATURATION_ES = 1.0e5
REASON_SATURATED = "saturated"
REASON_FEW_PIXELS = "few_pixels"
REASON_NO_LOSS = "no_aperture_loss"
NULL_SEED_OFFSET = 7919
NULL_MIN_SEPARATION_DURATIONS = 1.0
NULL_EXCLUSION_DURATIONS = 2.0


@dataclass(frozen=True)
class BlurMetrics:
    values: dict[str, float | int | bool | str | None]

    @property
    def insufficient(self) -> bool:
        return bool(self.values.get("insufficient_data"))


def _insufficient(reason: str, **extra: float | int) -> BlurMetrics:
    out: dict[str, float | int | bool | str | None] = {
        "insufficient_data": True,
        "insufficient_reason": reason,
    }
    out.update(extra)
    return BlurMetrics(out)


def _sky_level(image: np.ndarray, aperture: np.ndarray) -> float:
    outside = ~binary_dilation(aperture, iterations=2) & np.isfinite(image)
    if int(outside.sum()) < MIN_SKY_PIXELS:
        return 0.0
    return float(np.median(image[outside]))


def _weighted_fit(
    bases: Sequence[np.ndarray], target: np.ndarray, noise: np.ndarray, ok: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    design = np.stack([b[ok] / noise[ok] for b in bases], axis=1)
    y = target[ok] / noise[ok]
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    model = design @ coef
    chi2 = float(np.sum((y - model) ** 2))
    gram = np.linalg.pinv(design.T @ design)
    errors = np.sqrt(np.maximum(np.diag(gram), 0.0))
    return coef, errors, chi2


def _core_mask(profile: np.ndarray, aperture: np.ndarray, n_core: int) -> np.ndarray:
    ranked = np.argsort(np.where(aperture, profile, -np.inf).ravel())[::-1][:n_core]
    core = np.zeros(profile.shape, dtype=bool)
    core.ravel()[ranked] = True
    return core & aperture


def _box_mask(
    profile: np.ndarray, half: int, centre: tuple[float, float] | None = None
) -> np.ndarray:
    peak = np.unravel_index(
        int(np.argmax(np.where(np.isfinite(profile), profile, -np.inf))), profile.shape
    )
    iy, ix = int(peak[0]), int(peak[1])
    if centre is not None:
        cy, cx = centre
        if (
            math.isfinite(cy)
            and math.isfinite(cx)
            and 0 <= round(cy) < profile.shape[0]
            and 0 <= round(cx) < profile.shape[1]
        ):
            iy, ix = round(cy), round(cx)
    box = np.zeros(profile.shape, dtype=bool)
    box[max(iy - half, 0) : iy + half + 1, max(ix - half, 0) : ix + half + 1] = True
    return box


def concentration_series(
    cube: np.ndarray, core: np.ndarray, box: np.ndarray, sky: float
) -> np.ndarray:
    core_flux = np.nansum(cube[:, core], axis=1) - sky * float(core.sum())
    box_flux = np.nansum(cube[:, box], axis=1) - sky * float(box.sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(box_flux > 0.0, core_flux / box_flux, np.nan)
    return np.asarray(out, dtype=np.float64)


def _window_change(
    time: np.ndarray, series: np.ndarray, centre: float, duration_d: float, quality: np.ndarray
) -> float:
    good = np.isfinite(series) & np.isfinite(time) & (quality == 0)
    with np.errstate(invalid="ignore"):
        offset = np.abs(time - centre)
    inside = good & (offset <= 0.5 * duration_d)
    outside = good & (offset >= duration_d) & (offset <= 5.0 * duration_d)
    in_index = np.flatnonzero(inside)
    out_index = np.flatnonzero(outside)
    if in_index.size < 3 or out_index.size < 3 * in_index.size:
        return NAN
    blocks = _baseline_blocks(in_index, out_index, int(in_index.size))
    if len(blocks.segments) < MIN_BASELINE_BLOCKS or min(blocks.n_before, blocks.n_after) < 1:
        return NAN
    block_times = np.array([float(time[s].mean()) for s in blocks.segments])
    block_values = np.array([[float(np.mean(series[s]))] for s in blocks.segments])
    predicted, _, _, _ = _linear_prediction(block_times, block_values, float(time[in_index].mean()))
    return float(np.mean(series[in_index]) - predicted[0])


def _null_changes(
    time: np.ndarray,
    series: np.ndarray,
    quality: np.ndarray,
    event: EventRecord,
    duration_d: float,
    n_windows: int,
    seed: int,
) -> list[float]:
    rng = np.random.default_rng(seed + NULL_SEED_OFFSET)
    with np.errstate(invalid="ignore"):
        clear = np.abs(time - event.t0) > NULL_EXCLUSION_DURATIONS * duration_d
    usable = np.isfinite(time) & (quality == 0) & clear & np.isfinite(series)
    candidates = np.flatnonzero(usable)
    chosen: list[float] = []
    values: list[float] = []
    for index in rng.permutation(candidates):
        centre = float(time[index])
        if any(
            abs(centre - other) < NULL_MIN_SEPARATION_DURATIONS * duration_d for other in chosen
        ):
            continue
        value = _window_change(time, series, centre, duration_d, quality)
        if math.isfinite(value):
            chosen.append(centre)
            values.append(value)
        if len(values) >= n_windows:
            break
    return values


def blur_metrics(
    tpf: TpfData,
    event: EventRecord,
    cfg: SoloConfig,
    *,
    exclude: Sequence[EventRecord] | None = None,
    seed: int = 0,
) -> BlurMetrics:
    settings: BlurVetConfig = cfg.vetting.blur
    time = np.asarray(tpf.time, dtype=np.float64)
    quality = np.asarray(tpf.quality)
    in_mask, out_mask = transit_masks(time, quality, event.t0, event.duration_h)
    if exclude:
        out_mask = out_mask & ~_exclusion_mask(time, exclude)
    aperture = _usable_aperture(tpf)
    if int(aperture.sum()) == 0:
        return _insufficient(REASON_NO_APERTURE)
    cube = _as_cube(tpf.flux)
    finite_rows = np.isfinite(cube[:, aperture]).all(axis=1)
    in_index = np.flatnonzero(in_mask & finite_rows)
    out_index = np.flatnonzero(out_mask & finite_rows)
    n_in, n_out = int(in_index.size), int(out_index.size)
    centroid_cfg = cfg.vetting.centroid
    if n_in < centroid_cfg.min_in_cadences or n_out < centroid_cfg.min_out_cadences:
        return _insufficient(REASON_FEW_CADENCES, n_in=n_in, n_out=n_out)
    usable_time = time[finite_rows & (quality == 0) & np.isfinite(time)]
    edge = _data_edge_distance(usable_time, float(time[in_index[0]]), float(time[in_index[-1]]))
    if edge < EDGE_MARGIN_D:
        return _insufficient(REASON_NEAR_EDGE, n_in=n_in, n_out=n_out, gap_distance_d=edge)
    baseline = _baseline_blocks(in_index, out_index, n_in)
    if (
        len(baseline.segments) < MIN_BASELINE_BLOCKS
        or min(baseline.n_before, baseline.n_after) < MIN_SIDE_BLOCKS
    ):
        return _insufficient(REASON_BASELINE, n_in=n_in, n_out=n_out)
    diff, noise = _pixel_difference(cube, in_index, baseline, time)
    out_mean = _nanmean_rows(cube[out_index])
    sky = _sky_level(out_mean, aperture)
    profile = np.where(np.isfinite(out_mean), np.clip(out_mean - sky, 0.0, None), 0.0)
    peak = float(np.nanmax(out_mean)) if np.isfinite(out_mean).any() else NAN
    if peak >= SATURATION_ES:
        return _insufficient(REASON_SATURATED, peak_es=peak)
    ok = np.isfinite(diff) & np.isfinite(noise) & (noise > 0.0) & np.isfinite(out_mean)
    if int(ok.sum()) < MIN_FIT_PIXELS:
        return _insufficient(REASON_FEW_PIXELS, n_pixels=int(ok.sum()))
    blur_basis = profile - gaussian_filter(profile, settings.blur_sigma_px)
    grad_y, grad_x = np.gradient(profile)
    ones = np.ones_like(profile)
    coef_dim, err_dim, chi2_dim = _weighted_fit([profile, ones], diff, noise, ok)
    coef_full, err_full, chi2_full = _weighted_fit(
        [profile, blur_basis, grad_x, grad_y, ones], diff, noise, ok
    )
    chi2_const = _weighted_fit([ones], diff, noise, ok)[2]
    total = float(np.sum(profile[aperture & ok]))
    aperture_loss = float(np.sum(diff[aperture & ok]))
    blur_loss = float(coef_full[1] * np.sum(blur_basis[aperture & ok]))
    dim_loss = float(coef_full[0] * np.sum(profile[aperture & ok]))
    ring = binary_dilation(aperture, iterations=1) & ~aperture & ok
    ring_change = float(np.sum(diff[ring])) if ring.any() else NAN
    target_col, target_row = target_pixel(tpf)
    core = _core_mask(profile, aperture, settings.core_pixels)
    box = _box_mask(profile, settings.box_half_px, (target_row, target_col))
    box_row, box_col = (int(v[0]) for v in np.nonzero(box))
    outside = ~aperture & ok
    outside_change = float(np.sum(diff[outside])) if outside.any() else NAN
    outside_sigma = float(np.sqrt(np.sum(noise[outside] ** 2))) if outside.any() else NAN
    aperture_sigma = float(np.sqrt(np.sum(noise[aperture & ok] ** 2)))
    stamp_sigma = math.hypot(aperture_sigma, outside_sigma) if math.isfinite(outside_sigma) else NAN
    core_total = float(np.sum(profile[core & ok]))
    core_loss = float(np.sum(diff[core & ok]))
    series = concentration_series(cube, core, box, sky)
    duration_d = event.duration_h / HOURS_PER_DAY
    change = _window_change(time, series, event.t0, duration_d, quality)
    null = _null_changes(time, series, quality, event, duration_d, settings.null_windows, seed)
    conc_z = NAN
    conc_sigma = NAN
    if len(null) >= 5 and math.isfinite(change):
        centre = float(np.median(null))
        conc_sigma = MAD_TO_SIGMA * float(np.median(np.abs(np.asarray(null) - centre)))
        if conc_sigma > 0.0:
            conc_z = (change - centre) / conc_sigma
    with np.errstate(invalid="ignore", divide="ignore"):
        depth_ap = aperture_loss / total * PPM if total > 0.0 else NAN
        depth_core = core_loss / core_total * PPM if core_total > 0.0 else NAN
    values: dict[str, float | int | bool | str | None] = {
        "insufficient_data": False,
        "n_in": n_in,
        "n_out": n_out,
        "n_pixels": int(ok.sum()),
        "peak_es": peak,
        "sky_es": sky,
        "aperture_loss_es": aperture_loss,
        "aperture_depth_ppm": depth_ap,
        "core_depth_ppm": depth_core,
        "core_depth_ratio": depth_core / depth_ap if depth_ap and depth_ap > 0.0 else NAN,
        "ring_change_es": ring_change,
        "target_row": float(target_row),
        "target_col": float(target_col),
        "box_row": box_row,
        "box_col": box_col,
        "outside_change_es": outside_change,
        "outside_sigma_es": outside_sigma,
        "outside_z": -outside_change / outside_sigma
        if math.isfinite(outside_change) and math.isfinite(outside_sigma) and outside_sigma > 0.0
        else NAN,
        "moved_share": -outside_change / aperture_loss
        if aperture_loss > 0.0 and math.isfinite(outside_change)
        else NAN,
        "stamp_change_es": aperture_loss + outside_change if math.isfinite(outside_change) else NAN,
        "aperture_sigma_es": aperture_sigma,
        "stamp_z": (aperture_loss + outside_change) / stamp_sigma
        if math.isfinite(outside_change) and math.isfinite(stamp_sigma) and stamp_sigma > 0.0
        else NAN,
        "ring_gain": -ring_change / aperture_loss
        if aperture_loss > 0.0 and math.isfinite(ring_change)
        else NAN,
        "dim_only_ppm": float(coef_dim[0]) * PPM,
        "dim_only_sigma_ppm": float(err_dim[0]) * PPM,
        "dim_ppm": float(coef_full[0]) * PPM,
        "dim_sigma_ppm": float(err_full[0]) * PPM,
        "dim_z": float(coef_full[0] / err_full[0]) if err_full[0] > 0.0 else NAN,
        "blur_coef": float(coef_full[1]),
        "blur_sigma": float(err_full[1]),
        "blur_z": float(coef_full[1] / err_full[1]) if err_full[1] > 0.0 else NAN,
        "shift_x_z": float(coef_full[2] / err_full[2]) if err_full[2] > 0.0 else NAN,
        "shift_y_z": float(coef_full[3] / err_full[3]) if err_full[3] > 0.0 else NAN,
        "blur_share": blur_loss / aperture_loss if aperture_loss > 0.0 else NAN,
        "dim_share": dim_loss / aperture_loss if aperture_loss > 0.0 else NAN,
        "chi2_const": chi2_const,
        "chi2_dim": chi2_dim,
        "chi2_full": chi2_full,
        "dchi2_blur": chi2_dim - chi2_full,
        "concentration_change_ppm": change * PPM if math.isfinite(change) else NAN,
        "concentration_null_sigma_ppm": conc_sigma * PPM if math.isfinite(conc_sigma) else NAN,
        "concentration_z": conc_z,
        "concentration_null_n": len(null),
    }
    return BlurMetrics(values)
