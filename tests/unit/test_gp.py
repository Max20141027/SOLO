from __future__ import annotations

import time as time_module

import numpy as np
import pytest
from solo.config import SoloConfig
from solo.models import Interval
from solo.stages.s2_detrend.gp import GPDetrender

DEPTH_PPM = 1000.0
INGRESS_FRAC = 0.15
DURATIONS_H = [4.0, 12.0, 24.0]
SIGMA_PPM = 200.0
ROTATION_PERIOD_D = 3.0
ROTATION_AMP_FRAC = 0.01
N_DAYS = 27.0
CADENCE_S = 120.0
CADENCE_D = CADENCE_S / 86400.0
T_START = 1325.0
WHITE_SEED = 3


def _trapezoid(dt_d: np.ndarray, duration_h: float, ingress_frac: float) -> np.ndarray:
    half = 0.5 * duration_h / 24.0
    t12 = ingress_frac * duration_h / 24.0
    x = np.abs(dt_d)
    prof = np.zeros_like(x)
    prof[x <= half - t12] = 1.0
    ramp = (x > half - t12) & (x < half)
    prof[ramp] = (half - x[ramp]) / t12
    return prof


def _window_d(duration_h: float) -> float:
    return max(0.5, 3.0 * duration_h / 24.0)


def _rotating_star(n_days: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = round(n_days / CADENCE_D)
    time = T_START + CADENCE_D * np.arange(n)
    flux = 1.0 + ROTATION_AMP_FRAC * np.sin(2.0 * np.pi * time / ROTATION_PERIOD_D)
    flux += rng.normal(0.0, SIGMA_PPM * 1e-6, n)
    flux_err = np.full(n, SIGMA_PPM * 1e-6)
    return time, flux, flux_err


def _segments(time: np.ndarray) -> list[Interval]:
    return [Interval(start=float(time[0]), end=float(time[-1]), kind="segment")]


def _inject(flux: np.ndarray, time: np.ndarray, t0: float, duration_h: float) -> np.ndarray:
    return flux * (1.0 - DEPTH_PPM * 1e-6 * _trapezoid(time - t0, duration_h, INGRESS_FRAC))


def _recovered_fraction(
    trend: np.ndarray, flux: np.ndarray, time: np.ndarray, t0: float, duration_h: float
) -> float:
    d = duration_h / 24.0
    dt = np.abs(time - t0)
    finite = np.isfinite(trend)
    inside = finite & (dt < 0.4 * d)
    outside = finite & (dt > 0.75 * d)
    assert inside.sum() >= 3, "too few in-transit cadences with a defined trend"
    flat = flux / trend
    depth_ppm = (np.median(flat[outside]) - np.median(flat[inside])) * 1e6
    return float(depth_ppm / DEPTH_PPM)


@pytest.mark.parametrize("duration_h", DURATIONS_H)
def test_c4_gp_masked_recovery(cfg: SoloConfig, duration_h: float) -> None:
    time, flux0, flux_err = _rotating_star(N_DAYS, WHITE_SEED)
    t0 = T_START + N_DAYS / 2.0
    flux = _inject(flux0, time, t0, duration_h)
    segments = _segments(time)
    window = _window_d(duration_h)
    d = duration_h / 24.0

    mask = np.abs(time - t0) < 0.75 * d
    usable_masked = np.ones(time.size, dtype=bool) & ~mask
    usable_first = np.ones(time.size, dtype=bool)

    det_masked = GPDetrender(cfg)
    trend_masked = det_masked.fit_trend(
        time, flux, flux_err, usable_masked, window_d=window, segments=segments
    )
    det_first = GPDetrender(cfg)
    trend_first = det_first.fit_trend(
        time, flux, flux_err, usable_first, window_d=window, segments=segments
    )

    masked = _recovered_fraction(trend_masked, flux, time, t0, duration_h)
    first = _recovered_fraction(trend_first, flux, time, t0, duration_h)
    print(
        f"[C4 gp] duration {duration_h:4.1f} h window {window:.2f} d: "
        f"masked {masked:.3f}  first-pass (unmasked) {first:.3f}"
    )

    params = det_masked.params()
    assert params["rho_d"] >= window - 1e-9
    assert params["period_d"] >= window - 1e-9

    assert masked >= 0.90
    assert 0.0 < first < masked


def test_gp_removes_rotation_signal(cfg: SoloConfig) -> None:
    time, flux, flux_err = _rotating_star(N_DAYS, WHITE_SEED)
    segments = _segments(time)
    window = _window_d(DURATIONS_H[0])
    usable = np.ones(time.size, dtype=bool)

    detrender = GPDetrender(cfg)
    trend = detrender.fit_trend(time, flux, flux_err, usable, window_d=window, segments=segments)

    assert np.isfinite(trend).all()
    flat = flux / trend
    rms_ppm = float(np.std(flat - 1.0) * 1e6)
    print(f"[gp rotation removal] rms of flux/trend - 1: {rms_ppm:.1f} ppm (sigma {SIGMA_PPM} ppm)")
    assert rms_ppm < 1.5 * SIGMA_PPM

    params = detrender.params()
    assert params["optimizer"] == cfg.detrend.gp.optimizer
    assert params["n_fit"] == time.size
    assert 1.5 <= params["period_d"] <= 6.0


@pytest.mark.slow
def test_gp_runtime_20000_points(cfg: SoloConfig) -> None:
    n_days = 20_000 * CADENCE_D
    time, flux, flux_err = _rotating_star(n_days, WHITE_SEED)
    assert time.size >= 20_000
    segments = _segments(time)
    usable = np.ones(time.size, dtype=bool)

    detrender = GPDetrender(cfg)
    t0 = time_module.perf_counter()
    trend = detrender.fit_trend(
        time, flux, flux_err, usable, window_d=_window_d(4.0), segments=segments
    )
    elapsed = time_module.perf_counter() - t0
    print(f"[gp runtime] {time.size} points fit in {elapsed:.3f} s")

    assert np.isfinite(trend).all()
    assert elapsed < 5.0


def test_gp_nan_outside_segments_and_too_few_points(cfg: SoloConfig) -> None:
    time, flux, flux_err = _rotating_star(N_DAYS, WHITE_SEED)
    segments = [Interval(start=float(time[0]), end=float(time[len(time) // 2]), kind="segment")]
    usable = np.ones(time.size, dtype=bool)

    detrender = GPDetrender(cfg)
    trend = detrender.fit_trend(
        time, flux, flux_err, usable, window_d=_window_d(4.0), segments=segments
    )
    outside = time > segments[0].end
    assert np.isnan(trend[outside]).all()
    assert np.isfinite(trend[~outside]).all()

    usable_sparse = np.zeros(time.size, dtype=bool)
    usable_sparse[0] = True
    det2 = GPDetrender(cfg)
    trend2 = det2.fit_trend(
        time, flux, flux_err, usable_sparse, window_d=_window_d(4.0), segments=segments
    )
    assert np.isnan(trend2).all()
    assert det2.params()["fallback"] is True


def test_gp_shape_and_window_validation(cfg: SoloConfig) -> None:
    time, flux, flux_err = _rotating_star(N_DAYS, WHITE_SEED)
    usable = np.ones(time.size, dtype=bool)
    detrender = GPDetrender(cfg)
    with pytest.raises(ValueError):
        detrender.fit_trend(time, flux, flux_err, usable[:-1], window_d=0.5, segments=[])
    with pytest.raises(ValueError):
        detrender.fit_trend(time, flux, flux_err, usable, window_d=0.0, segments=[])
