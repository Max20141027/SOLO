from __future__ import annotations

import numpy as np
import pytest
from solo.models import Interval
from solo.stages.s2_detrend import cdpp_ppm, point_scatter_ppm, red_noise_beta
from solo.stages.s2_detrend.base import DEFAULT_MIN_POINTS_PER_BIN, _binned_means

CADENCE_D = 120.0 / 86400.0
SIGMA_PPM = 200.0
N_DAYS = 27.4
T_START = 1325.0


def _white_noise(seed: int, sigma_ppm: float = SIGMA_PPM) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = round(N_DAYS / CADENCE_D)
    time = T_START + CADENCE_D * np.arange(n)
    flux = 1.0 + rng.normal(0.0, sigma_ppm * 1e-6, n)
    return time, flux


def _sinusoid(time: np.ndarray, period_d: float, amplitude_ppm: float) -> np.ndarray:
    return amplitude_ppm * 1e-6 * np.sin(2.0 * np.pi * (time - time[0]) / period_d)


def test_cdpp_white_noise_1h_matches_sigma_over_sqrt_n() -> None:
    time, flux = _white_noise(seed=7)
    usable = np.ones(time.size, dtype=bool)
    got = cdpp_ppm(time, flux, usable, 1.0)
    expected = SIGMA_PPM / np.sqrt(30.0)
    assert abs(got - expected) / expected < 0.25


def test_cdpp_scales_as_inverse_sqrt_of_timescale_for_white_noise() -> None:
    time, flux = _white_noise(seed=8)
    usable = np.ones(time.size, dtype=bool)
    c_half = cdpp_ppm(time, flux, usable, 0.5)
    c_two = cdpp_ppm(time, flux, usable, 2.0)
    assert abs(c_half / c_two - 2.0) < 0.5


def test_point_scatter_recovers_sigma() -> None:
    time, flux = _white_noise(seed=9)
    usable = np.ones(time.size, dtype=bool)
    got = point_scatter_ppm(flux, usable)
    assert abs(got - SIGMA_PPM) / SIGMA_PPM < 0.10


def test_cdpp_ignores_unusable_cadences_and_nans() -> None:
    time, flux = _white_noise(seed=10)
    usable = np.ones(time.size, dtype=bool)
    clean = cdpp_ppm(time, flux, usable, 1.0)
    dirty = flux.copy()
    bad = np.zeros(time.size, dtype=bool)
    bad[::50] = True
    dirty[bad] = 1.5
    usable_dirty = ~bad
    dirty[7] = np.nan
    got = cdpp_ppm(time, dirty, usable_dirty, 1.0)
    assert np.isfinite(got)
    assert abs(got - clean) / clean < 0.15


def test_cdpp_undefined_with_too_few_points() -> None:
    time = T_START + CADENCE_D * np.arange(2)
    flux = np.ones(2)
    usable = np.ones(2, dtype=bool)
    assert np.isnan(cdpp_ppm(time, flux, usable, 1.0))
    assert np.isnan(red_noise_beta(time, flux, usable, 1.0))
    assert np.isnan(point_scatter_ppm(flux, np.zeros(2, dtype=bool)))


def test_cdpp_rejects_bad_inputs() -> None:
    time, flux = _white_noise(seed=11)
    usable = np.ones(time.size, dtype=bool)
    with pytest.raises(ValueError):
        cdpp_ppm(time, flux, usable, 0.0)
    with pytest.raises(ValueError):
        cdpp_ppm(time, flux[:-1], usable, 1.0)


def test_beta_is_one_for_white_noise() -> None:
    time, flux = _white_noise(seed=12)
    usable = np.ones(time.size, dtype=bool)
    beta_1h = red_noise_beta(time, flux, usable, 1.0)
    beta_6h = red_noise_beta(time, flux, usable, 6.0)
    assert beta_1h >= 1.0 and beta_6h >= 1.0
    assert beta_1h < 1.15
    assert beta_6h < 1.25


def test_beta_exceeds_one_with_a_6h_sinusoid() -> None:
    time, flux = _white_noise(seed=13)
    usable = np.ones(time.size, dtype=bool)
    red = flux + _sinusoid(time, period_d=6.0 / 24.0, amplitude_ppm=300.0)
    assert red_noise_beta(time, red, usable, 1.0) > 1.3
    assert red_noise_beta(time, red, usable, 2.0) > 1.3


def test_beta_at_6h_exceeds_one_with_a_2day_sinusoid() -> None:
    time, flux = _white_noise(seed=14)
    usable = np.ones(time.size, dtype=bool)
    red = flux + _sinusoid(time, period_d=2.0, amplitude_ppm=300.0)
    assert red_noise_beta(time, red, usable, 6.0) > 1.3


def _two_runs_with_a_15h_gap(offset_ppm: float) -> tuple[np.ndarray, np.ndarray, list[Interval]]:
    n_per_run = round(4.0 * 3600.0 / 120.0)
    t1 = T_START + CADENCE_D * np.arange(n_per_run)
    t2 = t1[-1] + 15.0 / 24.0 + CADENCE_D * (1 + np.arange(n_per_run))
    time = np.concatenate([t1, t2])
    flux = np.concatenate([np.full(n_per_run, 1.0), np.full(n_per_run, 1.0 + offset_ppm * 1e-6)])
    segments = [
        Interval(start=float(t1[0]), end=float(t1[-1]), kind="segment"),
        Interval(start=float(t2[0]), end=float(t2[-1]), kind="segment"),
    ]
    return time, flux, segments


def test_binned_means_without_segments_merges_across_a_real_gap_at_24h() -> None:
    time, flux, _ = _two_runs_with_a_15h_gap(offset_ppm=800.0)
    usable = np.ones(time.size, dtype=bool)
    means, counts = _binned_means(time, flux, usable, 24.0, DEFAULT_MIN_POINTS_PER_BIN)
    assert means.size == 1
    assert counts[0] == time.size
    assert abs((means[0] - 1.0) * 1e6 - 400.0) < 1.0


def test_binned_means_with_segments_restarts_at_the_segment_boundary() -> None:
    time, flux, segments = _two_runs_with_a_15h_gap(offset_ppm=800.0)
    usable = np.ones(time.size, dtype=bool)
    means, counts = _binned_means(
        time, flux, usable, 24.0, DEFAULT_MIN_POINTS_PER_BIN, segments=segments
    )
    assert means.size == 2
    assert np.allclose(np.sort((means - 1.0) * 1e6), [0.0, 800.0], atol=1.0)
    assert counts.sum() == time.size


def test_cdpp_ppm_with_segments_recovers_per_segment_offset_at_24h() -> None:
    time, flux, segments = _two_runs_with_a_15h_gap(offset_ppm=800.0)
    usable = np.ones(time.size, dtype=bool)
    assert np.isnan(cdpp_ppm(time, flux, usable, 24.0))
    got = cdpp_ppm(time, flux, usable, 24.0, segments=segments)
    assert np.isfinite(got)
    assert got > 300.0


def test_binned_means_segments_do_not_change_a_gap_free_result() -> None:
    time, flux = _white_noise(seed=15)
    usable = np.ones(time.size, dtype=bool)
    segments = [Interval(start=float(time[0]), end=float(time[-1]), kind="segment")]
    without = cdpp_ppm(time, flux, usable, 6.0)
    with_seg = cdpp_ppm(time, flux, usable, 6.0, segments=segments)
    assert without == with_seg
