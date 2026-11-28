from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.fft as sfft
from numba import njit
from scipy.signal import fftconvolve

from solo.config import SoloConfig
from solo.logging import get_logger
from solo.stages.s3_search.events import Peak
from solo.stages.s3_search.templates import HOURS_PER_DAY, Template

log = get_logger(__name__)

MAD_TO_SIGMA = 1.4826

_MIN_LOCAL_POINTS = 3


@dataclass
class GridData:
    t0: float
    cadence_d: float
    t: np.ndarray
    y: np.ndarray
    w: np.ndarray
    has_data: np.ndarray

    @property
    def n(self) -> int:
        return int(self.t.size)


@dataclass
class TemplateResponse:
    template: Template
    num: np.ndarray
    den: np.ndarray
    snr_white: np.ndarray
    snr_emp: np.ndarray
    depth: np.ndarray
    coverage: np.ndarray


def to_uniform_grid(
    time: np.ndarray, flux_flat: np.ndarray, usable: np.ndarray, cadence_d: float
) -> GridData:
    time = np.asarray(time, dtype=np.float64)
    flux_flat = np.asarray(flux_flat, dtype=np.float64)
    usable = np.asarray(usable, dtype=bool)
    if not cadence_d > 0.0:
        raise ValueError(f"cadence_d must be positive, got {cadence_d}")
    if time.shape != flux_flat.shape or time.shape != usable.shape:
        raise ValueError("time, flux_flat and usable must have the same shape")
    if time.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return GridData(0.0, cadence_d, empty, empty.copy(), empty.copy(), np.zeros(0, dtype=bool))
    if np.any(np.diff(time) <= 0.0):
        raise ValueError("time must be strictly increasing")
    t0 = float(time[0])
    n = int(np.rint((time[-1] - t0) / cadence_d)) + 1
    ok = usable & np.isfinite(flux_flat)
    idx = np.rint((time[ok] - t0) / cadence_d).astype(np.int64)
    counts = np.bincount(idx, minlength=n).astype(np.float64)
    sums = np.bincount(idx, weights=1.0 - flux_flat[ok], minlength=n)
    has_data = counts > 0
    collided = counts > 1
    n_collisions = int(collided.sum())
    if n_collisions:
        first_cell = int(np.flatnonzero(collided)[0])
        log.warning(
            "to_uniform_grid: colliding cadences were merged",
            n_collisions=n_collisions,
            n_merged_cadences=int(counts[collided].sum()),
            n_cells=n,
            cadence_d=cadence_d,
            first_collision_t=float(t0 + cadence_d * first_cell),
        )
    y = np.zeros(n, dtype=np.float64)
    y[has_data] = sums[has_data] / counts[has_data]
    w = has_data.astype(np.float64)
    t = t0 + cadence_d * np.arange(n, dtype=np.float64)
    return GridData(t0=t0, cadence_d=cadence_d, t=t, y=y, w=w, has_data=has_data)


@njit(cache=False)
def local_noise(y: np.ndarray, has_data: np.ndarray, window_cadences: int) -> np.ndarray:
    n = y.size
    half = window_cadences // 2
    out = np.empty(n, dtype=np.float64)

    n_data = 0
    for j in range(n):
        if has_data[j]:
            n_data += 1
    if n_data == 0:
        global_sigma = np.nan
    else:
        g = np.empty(n_data, dtype=np.float64)
        m = 0
        for j in range(n):
            if has_data[j]:
                g[m] = y[j]
                m += 1
        global_sigma = MAD_TO_SIGMA * np.median(np.abs(g - np.median(g)))

    buf = np.empty(2 * half + 1, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        m = 0
        for j in range(lo, hi):
            if has_data[j]:
                buf[m] = y[j]
                m += 1
        if m >= _MIN_LOCAL_POINTS:
            v = buf[:m]
            out[i] = MAD_TO_SIGMA * np.median(np.abs(v - np.median(v)))
        else:
            out[i] = global_sigma
    return out


def correlate(y_w: np.ndarray, w: np.ndarray, kernel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    kernel = np.asarray(kernel, dtype=np.float64)
    if kernel.ndim != 1 or kernel.size % 2 == 0:
        raise ValueError("kernel must be one-dimensional with odd length")
    k_rev = kernel[::-1]
    num = fftconvolve(np.asarray(y_w, dtype=np.float64), k_rev, mode="same")
    den = fftconvolve(np.asarray(w, dtype=np.float64), k_rev * k_rev, mode="same")
    return num, den


def _kernel_matrix(kernels: list[np.ndarray], n_fft: int) -> np.ndarray:
    out = np.zeros((len(kernels), n_fft), dtype=np.float64)
    for row, k in enumerate(kernels):
        h = k.size // 2
        out[row, : h + 1] = k[h:]
        if h:
            out[row, n_fft - h :] = k[:h]
    return out


def _bank_correlate(x: np.ndarray, kernel_spectra: np.ndarray, n_fft: int, n: int) -> np.ndarray:
    spectrum = sfft.rfft(x, n=n_fft)
    return sfft.irfft(spectrum[None, :] * np.conj(kernel_spectra), n=n_fft, axis=1)[:, :n]


def _difference_series(y: np.ndarray, has_data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = y.size
    d = np.zeros(n, dtype=np.float64)
    hd = np.zeros(n, dtype=bool)
    if n > 1:
        pair = has_data[:-1] & has_data[1:]
        d[:-1][pair] = (y[1:] - y[:-1])[pair] / np.sqrt(2.0)
        hd[:-1] = pair
    return d, hd


def _local_sigma(grid: GridData, window_cadences: int) -> np.ndarray:
    d, hd = _difference_series(grid.y, grid.has_data)
    if int(hd.sum()) >= _MIN_LOCAL_POINTS:
        sigma = local_noise(d, hd, window_cadences)
    else:
        sigma = local_noise(grid.y, grid.has_data, window_cadences)
    good = np.isfinite(sigma) & (sigma > 0.0)
    if not good.any():
        raise ValueError("could not estimate the noise level (constant or empty data)")
    if not good.all():
        sigma = np.where(good, sigma, np.median(sigma[good]))
    return sigma


def _robust_scale(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(MAD_TO_SIGMA * np.median(np.abs(x - np.median(x))))


def run_matched_filter(
    grid: GridData, templates: list[Template], cfg: SoloConfig
) -> list[TemplateResponse]:
    n = grid.n
    if n == 0 or not bool(grid.has_data.any()):
        raise ValueError("grid has no usable cadences")
    if not templates:
        return []
    s = cfg.search

    window = max(_MIN_LOCAL_POINTS, int(np.rint(s.noise_window_h / HOURS_PER_DAY / grid.cadence_d)))
    sigma = _local_sigma(grid, window)
    w = np.where(grid.has_data, 1.0 / (sigma * sigma), 0.0)
    grid.w = w

    kernels = [tpl.kernel(grid.cadence_d) for tpl in templates]
    n_fft = int(sfft.next_fast_len(n + max(k.size for k in kernels), real=True))
    k_matrix = _kernel_matrix(kernels, n_fft)
    spectra = sfft.rfft(k_matrix, axis=1)
    spectra_sq = sfft.rfft(k_matrix * k_matrix, axis=1)
    k2_sum = np.array([float(np.sum(k * k)) for k in kernels])

    num = _bank_correlate(w * grid.y, spectra, n_fft, n)
    den = np.maximum(_bank_correlate(w, spectra_sq, n_fft, n), 0.0)
    observed = _bank_correlate(grid.has_data.astype(np.float64), spectra_sq, n_fft, n)
    coverage = np.clip(observed / k2_sum[:, None], 0.0, 1.0)
    valid = coverage >= s.min_coverage

    responses: list[TemplateResponse] = []
    for row, tpl in enumerate(templates):
        ok = valid[row] & (den[row] > 0.0)
        depth = np.zeros(n, dtype=np.float64)
        snr_signed = np.zeros(n, dtype=np.float64)
        depth[ok] = num[row][ok] / den[row][ok]
        snr_signed[ok] = num[row][ok] / np.sqrt(den[row][ok])
        snr_white = np.maximum(snr_signed, 0.0)
        scale = _robust_scale(snr_signed[ok])
        snr_emp = snr_white / scale if scale > 0.0 else np.zeros(n, dtype=np.float64)
        responses.append(
            TemplateResponse(
                template=tpl,
                num=num[row],
                den=den[row],
                snr_white=snr_white,
                snr_emp=snr_emp,
                depth=depth,
                coverage=coverage[row],
            )
        )
    return responses


def find_peaks(responses: list[TemplateResponse], grid: GridData, cfg: SoloConfig) -> list[Peak]:
    if not responses or grid.n == 0:
        return []
    s = cfg.search
    n = grid.n
    stat = np.stack([r.snr_emp for r in responses])
    valid = np.stack([r.coverage >= s.min_coverage for r in responses])
    stat = np.where(valid & (stat > 0.0), stat, 0.0)

    peaks: list[Peak] = []
    for _ in range(s.max_events_per_star):
        flat = int(np.argmax(stat))
        row, idx = divmod(flat, n)
        best = float(stat[row, idx])
        if not best > 0.0:
            break
        resp = responses[row]
        tpl = resp.template
        den = float(resp.den[idx])
        cov = float(resp.coverage[idx])
        threshold = s.snr_threshold + (s.partial_penalty if cov < s.partial_coverage else 0.0)
        t0 = float(grid.t[idx])
        peaks.append(
            Peak(
                t0=t0,
                template=tpl,
                depth=float(resp.depth[idx]),
                depth_err=float(den**-0.5) if den > 0.0 else float("inf"),
                snr_white=float(resp.snr_white[idx]),
                snr_emp=best,
                coverage=cov,
                index=idx,
                above_threshold=best >= threshold,
            )
        )
        before_d = after_d = s.peak_exclusion_durations * tpl.duration_d
        if tpl.family == "comet":
            after_d = max(after_d, tpl.support_d[1])
        offset = grid.t - t0
        for other_row, other in enumerate(responses):
            o_lo, o_hi = other.template.support_d
            half_d = 0.5 * other.template.duration_d
            left_d = before_d + max(o_hi, half_d)
            right_d = after_d + max(-o_lo, half_d)
            stat[other_row, (offset > -left_d) & (offset < right_d)] = 0.0
    return peaks
