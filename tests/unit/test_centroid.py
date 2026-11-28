from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from astropy.wcs import WCS
from scipy import stats
from solo.config import SoloConfig
from solo.data.tpf import TpfData
from solo.models import EventRecord
from solo.stages.s4_vetting import centroid

RA0 = 80.0
DEC0 = -30.0
PIXEL_SCALE = 21.0
CADENCE_D = 2.0 / 1440.0
TARGET_ID = 5_123_456_789_012_345_678
NEIGHBOUR_ID = 5_123_456_789_012_345_999
FAINT_NEIGHBOUR = ((8.0, 2.0, 100.0),)
METRIC_KEYS = {
    "n_in",
    "n_out",
    "shift_px",
    "shift_sigma",
    "dx_px",
    "dy_px",
    "diff_col",
    "diff_row",
    "diff_peak_snr",
    "diff_offset_px",
    "diff_offset_arcsec",
    "nearest_source_id",
    "nearest_source_sep_arcsec",
    "diff_matches_target",
    "aperture_n_pixels",
}
EXTRA_METRIC_KEYS = {
    "shift_sigma_white",
    "shift_dof",
    "n_blocks",
    "n_blocks_before",
    "n_blocks_after",
    "gap_distance_d",
    "n_in_expected",
    "in_coverage_frac",
}


def make_wcs(target: tuple[float, float], rotation_deg: float = 0.0) -> WCS:
    wcs = WCS(naxis=2)
    angle = math.radians(rotation_deg)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crpix = [target[0] + 1.0, target[1] + 1.0]
    wcs.wcs.crval = [RA0, DEC0]
    wcs.wcs.cdelt = [-PIXEL_SCALE / 3600.0, PIXEL_SCALE / 3600.0]
    wcs.wcs.cunit = ["deg", "deg"]
    wcs.wcs.pc = [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    return wcs


def psf(ny: int, nx: int, col: float, row: float, fwhm: float = 1.5) -> np.ndarray:
    sigma = fwhm / 2.3548
    y, x = np.mgrid[0:ny, 0:nx]
    return np.exp(-((x - col) ** 2 + (y - row) ** 2) / (2 * sigma**2)) / (2 * np.pi * sigma**2)


def make_event(t0: float, duration_h: float) -> EventRecord:
    return EventRecord(
        event_id="1-S002-01",
        tic_id=1,
        sector=2,
        t0=t0,
        duration_h=duration_h,
        depth_ppm=1.0e4,
        depth_err_ppm=100.0,
        snr_white=10.0,
        snr_emp=9.0,
        dlogl=50.0,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        rank_in_star=1,
    )


def simulate(
    *,
    n: int = 3000,
    ny: int = 11,
    nx: int = 11,
    target: tuple[float, float] = (5.0, 5.0),
    target_flux: float = 2000.0,
    neighbours: tuple[tuple[float, float, float], ...] = ((7.0, 5.0, 800.0),),
    dip_source: int = 0,
    depth: float = 0.01,
    duration_h: float = 2.15,
    noise: float = 2.0,
    seed: int = 1,
    rotation_deg: float = 0.0,
) -> tuple[TpfData, EventRecord, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    time = 1354.0 + CADENCE_D * np.arange(n)
    t0 = float(time[n // 2])
    in_transit = np.abs(time - t0) <= 0.5 * duration_h / 24.0
    sources = [(target[0], target[1], target_flux), *neighbours]
    cube = np.zeros((n, ny, nx))
    for k, (col, row, flux) in enumerate(sources):
        amplitude = flux * (1.0 - depth * in_transit if k == dip_source else np.ones(n))
        cube += amplitude[:, None, None] * psf(ny, nx, col, row)[None]
    cube += rng.normal(0.0, noise, cube.shape)
    aperture = np.zeros((ny, nx), dtype=bool)
    aperture[int(target[1]) - 1 : int(target[1]) + 2, int(target[0]) - 1 : int(target[0]) + 2] = (
        True
    )
    wcs = make_wcs(target, rotation_deg)
    data = TpfData(
        tic_id=1,
        sector=2,
        camera=1,
        ccd=1,
        time=time,
        flux=cube,
        flux_err=np.full_like(cube, noise),
        quality=np.zeros(n, dtype=np.int32),
        aperture=aperture,
        wcs=wcs,
        ra_deg=RA0,
        dec_deg=DEC0,
        pixel_scale_arcsec=PIXEL_SCALE,
    )
    positions = np.array([[c, r] for c, r, _ in sources], dtype=np.float64)
    sky = wcs.wcs_pix2world(positions, 0)
    frame = pd.DataFrame(
        {
            "source_id": np.array([TARGET_ID, NEIGHBOUR_ID][: len(sources)], dtype=np.int64),
            "ra": sky[:, 0],
            "dec": sky[:, 1],
        }
    )
    return data, make_event(t0, duration_h), frame


def numeric_values(metrics: dict[str, float | int | bool | str | None]) -> list[float]:
    return [float(v) for v in metrics.values() if isinstance(v, int | float)]


def test_flux_weighted_centroid_of_known_pixels() -> None:
    cube = np.zeros((3, 5, 6))
    cube[0, 2, 3] = 10.0
    cube[1, 1, 1] = 4.0
    cube[1, 1, 2] = 4.0
    cube[2, 4, 5] = 7.0
    cube[2, 0, 0] = 3.0
    xc, yc = centroid.flux_weighted_centroid(cube, np.ones((5, 6), dtype=bool))
    np.testing.assert_allclose(xc, [3.0, 1.5, 3.5])
    np.testing.assert_allclose(yc, [2.0, 1.0, 2.8])
    mask = np.ones((5, 6), dtype=bool)
    mask[0, 0] = False
    xc, yc = centroid.flux_weighted_centroid(cube, mask)
    assert xc[2] == pytest.approx(5.0) and yc[2] == pytest.approx(4.0)


def test_flux_weighted_centroid_marks_unusable_cadences_nan() -> None:
    cube = np.ones((4, 3, 3))
    cube[1, 1, 1] = np.nan
    cube[2] = -1.0
    cube[3, 0, 0] = np.nan
    mask = np.zeros((3, 3), dtype=bool)
    mask[1, :] = True
    xc, yc = centroid.flux_weighted_centroid(cube, mask)
    assert np.isfinite(xc[0]) and xc[0] == pytest.approx(1.0) and yc[0] == pytest.approx(1.0)
    assert np.isnan(xc[1]) and np.isnan(yc[1])
    assert np.isnan(xc[2]) and np.isnan(yc[2])
    assert xc[3] == pytest.approx(1.0)
    empty_x, empty_y = centroid.flux_weighted_centroid(cube, np.zeros((3, 3), dtype=bool))
    assert np.isnan(empty_x).all() and np.isnan(empty_y).all()
    with pytest.raises(ValueError):
        centroid.flux_weighted_centroid(cube, np.ones((2, 2), dtype=bool))
    single_x, single_y = centroid.flux_weighted_centroid(cube[0], mask)
    assert single_x.shape == (1,) and single_y.shape == (1,)


def test_transit_masks_window_edges_and_quality() -> None:
    t0 = 11.0
    duration_h = 3.0
    time = t0 + 0.01 + 0.05 * np.arange(-20, 20)
    quality = np.zeros(time.size, dtype=np.int32)
    inside, outside = centroid.transit_masks(time, quality, t0, duration_h)
    np.testing.assert_array_equal(np.flatnonzero(inside), [19, 20, 21])
    np.testing.assert_array_equal(np.flatnonzero(outside), [*range(8, 18), *range(23, 33)])
    assert not (inside & outside).any()
    quality[np.flatnonzero(inside)[0]] = 4096
    quality[np.flatnonzero(outside)[:2]] = 1
    time_nan = time.copy()
    time_nan[np.flatnonzero(outside)[5]] = np.nan
    flagged_in, flagged_out = centroid.transit_masks(time_nan, quality, t0, duration_h)
    assert flagged_in.sum() == 2
    assert flagged_out.sum() == 17
    narrow_in, narrow_out = centroid.transit_masks(
        time, np.zeros(time.size, dtype=np.int32), t0, duration_h, out_outer_durations=2.0
    )
    np.testing.assert_array_equal(np.flatnonzero(narrow_in), [19, 20, 21])
    np.testing.assert_array_equal(np.flatnonzero(narrow_out), [15, 16, 17, 23, 24])
    wide_in, wide_out = centroid.transit_masks(
        time, np.zeros(time.size, dtype=np.int32), t0, duration_h, out_inner_durations=2.0
    )
    assert wide_out.sum() < outside.sum() and wide_in.sum() == 3


def test_transit_masks_reject_invalid_windows() -> None:
    time = np.arange(10.0)
    quality = np.zeros(10, dtype=np.int32)
    with pytest.raises(ValueError):
        centroid.transit_masks(time, quality, 5.0, 0.0)
    with pytest.raises(ValueError):
        centroid.transit_masks(time, quality, 5.0, 2.0, out_inner_durations=0.2)
    with pytest.raises(ValueError):
        centroid.transit_masks(
            time, quality, 5.0, 2.0, out_inner_durations=3.0, out_outer_durations=2.0
        )
    with pytest.raises(ValueError):
        centroid.transit_masks(time, quality[:5], 5.0, 2.0)


def layout_masks(n: int = 44) -> tuple[np.ndarray, np.ndarray]:
    in_mask = np.zeros(n, dtype=bool)
    in_mask[20:24] = True
    out_mask = np.zeros(n, dtype=bool)
    out_mask[0:16] = True
    out_mask[28:44] = True
    return in_mask, out_mask


def block_series(
    in_value: float, before: list[float], after: list[float]
) -> tuple[np.ndarray, np.ndarray]:
    values = np.full(44, np.nan)
    values[20:24] = in_value
    for k, level in enumerate(before):
        values[12 - 4 * k : 16 - 4 * k] = level
    for k, level in enumerate(after):
        values[28 + 4 * k : 32 + 4 * k] = level
    centres = np.array(
        [13.5 - 4 * k for k in range(len(before))] + [29.5 + 4 * k for k in range(len(after))]
    )
    levels = np.array([*before, *after])
    return values, np.column_stack([centres, levels])


def independent_shift(
    in_x: float, in_y: float, blocks_x: np.ndarray, blocks_y: np.ndarray, t_in: float
) -> tuple[float, float, float, float]:
    t = blocks_x[:, 0]
    design = np.column_stack([np.ones(t.size), t - t.mean()])
    values = np.column_stack([blocks_x[:, 1], blocks_y[:, 1]])
    beta, *_ = np.linalg.lstsq(design, values, rcond=None)
    residual = values - design @ beta
    nu = t.size - 2
    scatter = residual.T @ residual / nu
    x0 = np.array([1.0, t_in - t.mean()])
    leverage = x0 @ np.linalg.inv(design.T @ design) @ x0
    delta = np.array([in_x, in_y]) - x0 @ beta
    t_squared = delta @ np.linalg.inv(scatter) @ delta / (1.0 + leverage)
    p_value = stats.f.sf(t_squared * (nu - 1) / (2.0 * nu), 2, nu - 1)
    return float(delta[0]), float(delta[1]), float(stats.norm.isf(p_value / 2.0)), float(t_squared)


BEFORE_X = [0.0100, 0.0101, 0.0099, 0.0102]
AFTER_X = [0.0103, 0.0098, 0.0104, 0.0100]
BEFORE_Y = [0.5000, 0.4996, 0.5003, 0.4999]
AFTER_Y = [0.5001, 0.5004, 0.4997, 0.5002]


def test_centroid_shift_definition_with_exact_numbers() -> None:
    in_mask, out_mask = layout_masks()
    xc, blocks_x = block_series(0.0106, BEFORE_X, AFTER_X)
    yc, blocks_y = block_series(0.5006, BEFORE_Y, AFTER_Y)
    result = centroid.centroid_shift(xc, yc, in_mask, out_mask)
    dx, dy, z, t_squared = independent_shift(0.0106, 0.5006, blocks_x, blocks_y, 21.5)
    assert (result.n_in, result.n_out) == (4, 32)
    assert (result.n_blocks, result.n_blocks_before, result.n_blocks_after) == (8, 4, 4)
    assert result.dof == 6.0
    assert result.dx == pytest.approx(dx, rel=1e-9) and result.dy == pytest.approx(dy, rel=1e-9)
    assert result.shift_px == pytest.approx(math.hypot(dx, dy), rel=1e-9)
    assert result.shift_sigma == pytest.approx(z, rel=1e-6)
    assert result.sigma_x > 0.0 and result.sigma_y > 0.0
    assert math.isfinite(result.shift_sigma_white)
    assert t_squared > 0.0


def test_centroid_shift_uses_the_time_axis_for_the_baseline_fit() -> None:
    in_mask, out_mask = layout_masks()
    xc, blocks_x = block_series(0.0106, BEFORE_X, AFTER_X)
    yc, blocks_y = block_series(0.5006, BEFORE_Y, AFTER_Y)
    uniform = centroid.centroid_shift(xc, yc, in_mask, out_mask)
    timed = centroid.centroid_shift(xc, yc, in_mask, out_mask, time=np.arange(44.0) * 0.5)
    assert timed.shift_sigma == pytest.approx(uniform.shift_sigma, rel=1e-9)
    skewed = np.arange(44.0)
    skewed[28:] += 40.0
    shifted = centroid.centroid_shift(xc, yc, in_mask, out_mask, time=skewed)
    assert shifted.shift_sigma != pytest.approx(uniform.shift_sigma, rel=1e-3)
    blocks_x[blocks_x[:, 0] > 21.5, 0] += 40.0
    blocks_y[blocks_y[:, 0] > 21.5, 0] += 40.0
    dx, _, z, _ = independent_shift(0.0106, 0.5006, blocks_x, blocks_y, 21.5)
    assert shifted.dx == pytest.approx(dx, rel=1e-9)
    assert shifted.shift_sigma == pytest.approx(z, rel=1e-6)


def test_centroid_shift_falls_back_to_the_white_noise_estimate_with_few_blocks() -> None:
    rng = np.random.default_rng(2)
    xc = rng.normal(0.0, 0.01, 40)
    yc = rng.normal(0.0, 0.01, 40)
    in_mask = np.zeros(40, dtype=bool)
    in_mask[:10] = True
    out_mask = ~in_mask
    xc[:10] += 0.05
    result = centroid.centroid_shift(xc, yc, in_mask, out_mask)
    assert result.n_blocks == 3 and math.isnan(result.dof)
    assert math.isfinite(result.shift_sigma) and result.shift_sigma == result.shift_sigma_white
    assert result.shift_sigma > 3.0
    sigma_out = 1.4826 * float(np.median(np.abs(xc[out_mask] - np.median(xc[out_mask]))))
    assert result.sigma_x == pytest.approx(sigma_out * math.sqrt(1 / 10 + 1 / 30), rel=1e-9)


def window_masks(n: int, centre: int, half: int) -> tuple[np.ndarray, np.ndarray]:
    in_mask = np.zeros(n, dtype=bool)
    in_mask[centre - half : centre + half] = True
    out_mask = np.zeros(n, dtype=bool)
    out_mask[centre - 10 * half : centre - 2 * half] = True
    out_mask[centre + 2 * half : centre + 10 * half] = True
    return in_mask, out_mask


def white_noise_draws(n_draws: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    in_mask, out_mask = window_masks(600, 300, 30)
    values = np.empty(n_draws)
    for k in range(n_draws):
        xc = 5.0 + rng.normal(0.0, 0.02, 600)
        yc = 5.0 + rng.normal(0.0, 0.05, 600)
        values[k] = centroid.centroid_shift(xc, yc, in_mask, out_mask).shift_sigma
    return values


def test_shift_sigma_is_a_calibrated_significance_on_white_noise() -> None:
    values = white_noise_draws(1200, seed=11)
    assert abs(float(np.mean(values >= 2.0)) - 0.0455) < 0.02
    assert float(np.mean(values >= 3.0)) < 0.009
    assert 0.55 < float(np.median(values)) < 0.8


def red_noise_series(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    phi = 0.998
    out = []
    for scale, white, slope in ((0.01, 0.003, 4e-6), (0.02, 0.004, -3e-6)):
        innovations = rng.normal(0.0, scale * math.sqrt(1 - phi**2), n)
        walk = np.empty(n)
        walk[0] = rng.normal(0.0, scale)
        for k in range(1, n):
            walk[k] = phi * walk[k - 1] + innovations[k]
        out.append(5.0 + walk + slope * np.arange(n) + rng.normal(0.0, white, n))
    return out[0], out[1]


def test_shift_sigma_stays_calibrated_on_red_noise_with_a_ramp() -> None:
    xc, yc = red_noise_series(9000, seed=4)
    rng = np.random.default_rng(8)
    calibrated, white = [], []
    for centre in rng.integers(1200, 7800, 400):
        in_mask, out_mask = window_masks(9000, int(centre), 60)
        result = centroid.centroid_shift(xc, yc, in_mask, out_mask)
        calibrated.append(result.shift_sigma)
        white.append(result.shift_sigma_white)
    assert float(np.mean(np.array(calibrated) >= 3.0)) < 0.04
    assert float(np.mean(np.array(calibrated) >= 2.0)) < 0.15
    assert float(np.mean(np.array(white) >= 3.0)) > 0.15


def test_shift_sigma_recovers_a_real_shift_inside_red_noise() -> None:
    xc, yc = red_noise_series(9000, seed=4)
    rng = np.random.default_rng(9)
    found = []
    for centre in rng.integers(1200, 7800, 100):
        in_mask, out_mask = window_masks(9000, int(centre), 60)
        shifted = xc.copy()
        shifted[in_mask] += 0.15
        found.append(centroid.centroid_shift(shifted, yc, in_mask, out_mask).shift_sigma >= 3.0)
    assert float(np.mean(found)) > 0.9


def test_a_single_outlier_cadence_does_not_drive_shift_sigma() -> None:
    in_mask, out_mask = window_masks(600, 300, 30)
    clean, spiked = [], []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        xc = 5.0 + rng.normal(0.0, 0.02, 600)
        yc = 5.0 + rng.normal(0.0, 0.05, 600)
        bad = xc.copy()
        bad[300] += 50.0 * 0.02
        clean.append(centroid.centroid_shift(xc, yc, in_mask, out_mask).shift_sigma)
        spiked.append(centroid.centroid_shift(bad, yc, in_mask, out_mask).shift_sigma)
    assert float(np.median(spiked)) == pytest.approx(float(np.median(clean)), abs=0.3)
    assert float(np.mean(np.array(spiked) >= 3.0)) < 0.05


def test_centroid_shift_ignores_nan_cadences_and_handles_empty_sets() -> None:
    xc = np.array([0.0, np.nan, 0.0, 1.0, 1.0, 1.0])
    yc = np.zeros(6)
    in_mask = np.array([True, True, False, False, False, False])
    out_mask = np.array([False, False, True, True, True, False])
    result = centroid.centroid_shift(xc, yc, in_mask, out_mask)
    assert (result.n_in, result.n_out) == (1, 3)
    assert result.dx == pytest.approx(-1.0)
    assert math.isfinite(result.shift_sigma)
    empty = centroid.centroid_shift(xc, yc, np.zeros(6, dtype=bool), ~in_mask)
    assert (empty.n_in, empty.n_out) == (0, 4)
    assert math.isnan(empty.shift_sigma) and math.isnan(empty.shift_px)
    flat = centroid.centroid_shift(np.zeros(6), yc, in_mask, out_mask)
    assert math.isfinite(flat.shift_sigma)


def test_difference_image_sign_and_nan_handling() -> None:
    n = 12
    cube = np.full((n, 3, 4), 100.0)
    in_mask = np.zeros(n, dtype=bool)
    in_mask[4:8] = True
    cube[in_mask, 1, 2] = 90.0
    cube[0, 0, 0] = np.nan
    cube[in_mask, 2, 3] = np.nan
    diff, out_mean, in_mean = centroid.difference_image(cube, in_mask, ~in_mask)
    assert diff.shape == out_mean.shape == in_mean.shape == (3, 4)
    assert diff[1, 2] == pytest.approx(10.0)
    assert in_mean[1, 2] == pytest.approx(90.0) and out_mean[1, 2] == pytest.approx(100.0)
    assert diff[0, 0] == pytest.approx(0.0)
    assert np.isnan(diff[2, 3])
    assert np.isfinite(diff).sum() == 11
    np.testing.assert_allclose(diff, out_mean - in_mean, equal_nan=True)


def test_difference_centroid_location_and_signal_to_noise() -> None:
    diff = np.zeros((7, 8))
    diff[3, 4] = 10.0
    diff[3, 5] = 5.0
    diff[2, 4] = 5.0
    diff[3, 3] = -50.0
    diff[6, 7] = 4.0
    col, row, snr = centroid.difference_centroid(diff)
    assert col == pytest.approx((4 * 10 + 5 * 5 + 4 * 5) / 20.0)
    assert row == pytest.approx((3 * 10 + 3 * 5 + 2 * 5) / 20.0)
    assert snr > 0.0
    _, _, scalar = centroid.difference_centroid(diff, noise=2.0)
    assert scalar == pytest.approx(5.0)
    grid = np.full(diff.shape, 1.0)
    grid[3, 4] = 0.5
    _, _, per_pixel = centroid.difference_centroid(diff, noise=grid)
    assert per_pixel == pytest.approx(20.0)
    tight_col, tight_row, _ = centroid.difference_centroid(diff, half_window=0)
    assert (tight_col, tight_row) == (4.0, 3.0)


def test_difference_centroid_clips_at_the_stamp_edge_and_rejects_empty_signal() -> None:
    diff = np.zeros((5, 5))
    diff[0, 4] = 6.0
    diff[1, 4] = 2.0
    diff[0, 3] = 2.0
    col, row, _ = centroid.difference_centroid(diff)
    assert col == pytest.approx((4 * 6 + 4 * 2 + 3 * 2) / 10.0)
    assert row == pytest.approx((0 * 6 + 1 * 2 + 0 * 2) / 10.0)
    for bad in (np.full((5, 5), np.nan), -np.ones((5, 5)), np.zeros((5, 5))):
        out = centroid.difference_centroid(bad)
        assert all(math.isnan(v) for v in out)
    nan_peak = np.zeros((5, 5))
    nan_peak[2, 2] = np.nan
    nan_peak[1, 1] = 3.0
    col, row, _ = centroid.difference_centroid(nan_peak)
    assert (col, row) == (1.0, 1.0)
    with pytest.raises(ValueError):
        centroid.difference_centroid(np.zeros((2, 3, 3)))


def test_sky_offsets_without_sources_and_with_incomplete_frames() -> None:
    data, _, frame = simulate()
    out = centroid.sky_offsets(7.0, 5.0, data, None)
    assert out["offset_px"] == pytest.approx(2.0, abs=1e-9)
    assert out["offset_col_px"] == pytest.approx(2.0, abs=1e-9)
    assert out["offset_row_px"] == pytest.approx(0.0, abs=1e-9)
    assert out["offset_arcsec"] == pytest.approx(2 * PIXEL_SCALE, rel=1e-5)
    assert out["target_col"] == pytest.approx(5.0, abs=1e-9)
    assert out["nearest_source_id"] is None and out["nearest_source_sep_arcsec"] is None
    assert out["nearest_source_index"] is None
    assert centroid.sky_offsets(7.0, 5.0, data, frame.iloc[:0])["nearest_source_id"] is None
    assert centroid.sky_offsets(7.0, 5.0, data, frame[["source_id"]])["nearest_source_id"] is None
    broken = frame.copy()
    broken.loc[1, "ra"] = np.nan
    picked = centroid.sky_offsets(7.0, 5.0, data, broken)
    assert picked["nearest_source_id"] == TARGET_ID and picked["nearest_source_index"] == 0
    no_ids = centroid.sky_offsets(7.0, 5.0, data, frame[["ra", "dec"]])
    assert no_ids["nearest_source_id"] is None and no_ids["nearest_source_index"] == 1
    with pytest.raises(ValueError):
        centroid.sky_offsets(float("nan"), 5.0, data, None)


def test_sky_offsets_identify_the_nearest_listed_source_exactly() -> None:
    data, _, frame = simulate()
    near_neighbour = centroid.sky_offsets(6.8, 5.1, data, frame)
    assert near_neighbour["nearest_source_id"] == NEIGHBOUR_ID
    assert near_neighbour["nearest_source_index"] == 1
    assert near_neighbour["nearest_source_sep_arcsec"] == pytest.approx(
        math.hypot(0.2, 0.1) * PIXEL_SCALE, rel=2e-3
    )
    on_target = centroid.sky_offsets(5.2, 4.9, data, frame)
    assert on_target["nearest_source_id"] == TARGET_ID


def test_wcs_round_trip_with_a_rotated_tan_solution() -> None:
    data, _, frame = simulate(rotation_deg=37.0, target=(4.4, 6.3))
    col, row = centroid.target_pixel(data)
    assert (col, row) == (pytest.approx(4.4, abs=1e-9), pytest.approx(6.3, abs=1e-9))
    for pixel in ((0.0, 0.0), (10.0, 10.0), (7.25, 3.5)):
        out = centroid.sky_offsets(pixel[0], pixel[1], data, None)
        back = data.wcs.wcs_world2pix(
            np.array([[out["ra_deg"], out["dec_deg"]]], dtype=np.float64), 0
        )
        np.testing.assert_allclose(back, [pixel], atol=1e-8)
        expected_px = math.hypot(pixel[0] - 4.4, pixel[1] - 6.3)
        assert out["offset_px"] == pytest.approx(expected_px, abs=1e-8)
        assert out["offset_arcsec"] == pytest.approx(expected_px * PIXEL_SCALE, rel=2e-3)
    neighbour = centroid.sky_offsets(7.0, 5.0, data, frame)
    assert neighbour["nearest_source_id"] == NEIGHBOUR_ID
    assert neighbour["nearest_source_sep_arcsec"] == pytest.approx(0.0, abs=1e-6)


def test_transit_on_the_target_gives_a_small_shift_and_an_on_target_difference_image(
    cfg: SoloConfig,
) -> None:
    data, event, frame = simulate(dip_source=0, depth=0.01, neighbours=FAINT_NEIGHBOUR)
    metrics = centroid.centroid_metrics(data, event, cfg, frame)
    assert set(metrics) == METRIC_KEYS | EXTRA_METRIC_KEYS
    assert metrics["shift_sigma"] is not None and float(metrics["shift_sigma"]) < 3.0
    assert float(metrics["shift_px"]) < 0.01
    assert float(metrics["diff_col"]) == pytest.approx(5.0, abs=0.15)
    assert float(metrics["diff_row"]) == pytest.approx(5.0, abs=0.15)
    assert float(metrics["diff_offset_px"]) < 0.3
    assert float(metrics["diff_offset_arcsec"]) < 0.3 * PIXEL_SCALE * 1.01
    assert float(metrics["diff_peak_snr"]) > 10.0
    assert metrics["diff_matches_target"] is True
    assert metrics["nearest_source_id"] == TARGET_ID
    assert metrics["aperture_n_pixels"] == 9
    assert metrics["n_in"] == 65 and metrics["n_out"] == 516
    assert metrics["n_blocks"] == 8 and metrics["shift_dof"] == 6.0
    assert metrics["in_coverage_frac"] == 1.0
    assert float(metrics["gap_distance_d"]) > 1.9
    assert all(math.isfinite(v) for v in numeric_values(metrics))


def test_transit_on_a_neighbour_gives_a_large_shift_and_an_off_target_difference_image(
    cfg: SoloConfig,
) -> None:
    data, event, frame = simulate(dip_source=1, depth=0.2)
    metrics = centroid.centroid_metrics(data, event, cfg, frame)
    assert set(metrics) == METRIC_KEYS | EXTRA_METRIC_KEYS
    assert float(metrics["shift_sigma"]) > 4.0
    assert float(metrics["shift_sigma_white"]) > 10.0
    assert float(metrics["dx_px"]) < 0.0
    assert abs(float(metrics["dy_px"])) < 0.01
    assert float(metrics["diff_col"]) == pytest.approx(7.0, abs=0.2)
    assert float(metrics["diff_row"]) == pytest.approx(5.0, abs=0.2)
    assert float(metrics["diff_offset_px"]) > 1.5
    assert float(metrics["diff_offset_arcsec"]) == pytest.approx(2 * PIXEL_SCALE, abs=5.0)
    assert metrics["diff_matches_target"] is False
    assert metrics["nearest_source_id"] == NEIGHBOUR_ID
    assert float(metrics["nearest_source_sep_arcsec"]) < 5.0
    assert all(math.isfinite(v) for v in numeric_values(metrics))


def test_contamination_is_found_with_a_rotated_solution_and_without_a_source_frame(
    cfg: SoloConfig,
) -> None:
    data, event, _ = simulate(dip_source=1, depth=0.2, rotation_deg=61.0)
    metrics = centroid.centroid_metrics(data, event, cfg)
    assert metrics["diff_matches_target"] is False
    assert metrics["nearest_source_id"] is None and metrics["nearest_source_sep_arcsec"] is None
    assert float(metrics["diff_offset_px"]) == pytest.approx(2.0, abs=0.25)


def test_the_match_threshold_follows_the_configuration(cfg: SoloConfig) -> None:
    data, event, frame = simulate(dip_source=1, depth=0.2)
    cfg.vetting.centroid.diff_offset_px_fail = 3.0
    assert centroid.centroid_metrics(data, event, cfg, frame)["diff_matches_target"] is True


def test_insufficient_cadences_are_reported_without_metrics(cfg: SoloConfig) -> None:
    data, event, frame = simulate(n=40)
    short = centroid.centroid_metrics(data, event, cfg, frame)
    assert short == {
        "insufficient_data": True,
        "insufficient_reason": "few_cadences",
        "n_in": 40,
        "n_out": 0,
    }
    data, event, frame = simulate()
    thin = make_event(float(data.time[300]), 0.05)
    out = centroid.centroid_metrics(data, thin, cfg, frame)
    assert out["insufficient_data"] is True and out["n_in"] == 1
    assert set(out) == {"insufficient_data", "insufficient_reason", "n_in", "n_out"}
    off = make_event(float(data.time[-1]) + 5.0, 2.0)
    assert centroid.centroid_metrics(data, off, cfg, frame) == {
        "insufficient_data": True,
        "insufficient_reason": "few_cadences",
        "n_in": 0,
        "n_out": 0,
    }
    cfg.vetting.centroid.min_out_cadences = 1000
    thin_out = centroid.centroid_metrics(data, event, cfg, frame)
    assert thin_out["insufficient_data"] is True
    assert thin_out["insufficient_reason"] == "few_cadences"


def test_nan_pixels_drop_only_the_affected_cadences(cfg: SoloConfig) -> None:
    data, event, frame = simulate(dip_source=0, depth=0.01, neighbours=FAINT_NEIGHBOUR)
    baseline = centroid.centroid_metrics(data, event, cfg, frame)
    in_mask, out_mask = centroid.transit_masks(data.time, data.quality, event.t0, event.duration_h)
    in_idx = np.flatnonzero(in_mask)[:10]
    out_idx = np.flatnonzero(out_mask)[:20]
    flux = data.flux.copy()
    flux[in_idx, 5, 5] = np.nan
    flux[out_idx, 4, 6] = np.nan
    flux[np.flatnonzero(out_mask)[40:60], 0, 0] = np.nan
    flux[np.flatnonzero(out_mask)[100]] = np.nan
    metrics = centroid.centroid_metrics(replace(data, flux=flux), event, cfg, frame)
    assert metrics["n_in"] == int(baseline["n_in"]) - 10
    assert metrics["n_out"] == int(baseline["n_out"]) - 21
    assert all(math.isfinite(v) for v in numeric_values(metrics))
    assert metrics["diff_matches_target"] is True
    assert float(metrics["shift_sigma"]) < 3.0
    assert float(metrics["diff_col"]) == pytest.approx(5.0, abs=0.15)


def test_a_permanently_dead_aperture_pixel_is_dropped_from_the_aperture(cfg: SoloConfig) -> None:
    data, event, frame = simulate(dip_source=0, depth=0.01, neighbours=FAINT_NEIGHBOUR)
    baseline = centroid.centroid_metrics(data, event, cfg, frame)
    flux = data.flux.copy()
    flux[:, 4, 4] = np.nan
    metrics = centroid.centroid_metrics(replace(data, flux=flux), event, cfg, frame)
    assert metrics["aperture_n_pixels"] == 8
    assert metrics["n_in"] == baseline["n_in"] and metrics["n_out"] == baseline["n_out"]
    assert all(math.isfinite(v) for v in numeric_values(metrics))
    assert float(metrics["diff_offset_px"]) < 0.5


def test_an_all_nan_aperture_is_insufficient(cfg: SoloConfig) -> None:
    data, event, frame = simulate()
    flux = data.flux.copy()
    flux[:, 3:8, 3:8] = np.nan
    metrics = centroid.centroid_metrics(replace(data, flux=flux), event, cfg, frame)
    assert metrics["insufficient_data"] is True and metrics["n_in"] == 0
    assert metrics["insufficient_reason"] == "no_aperture"
    empty = centroid.centroid_metrics(replace(data, aperture=np.zeros((11, 11), bool)), event, cfg)
    assert empty["insufficient_reason"] == "no_aperture" and empty["n_in"] == 0


def test_quality_flagged_cadences_never_enter_the_statistics(cfg: SoloConfig) -> None:
    data, event, frame = simulate(dip_source=1, depth=0.2, seed=5)
    in_mask, out_mask = centroid.transit_masks(data.time, data.quality, event.t0, event.duration_h)
    flagged = np.concatenate([np.flatnonzero(in_mask)[5:15], np.flatnonzero(out_mask)[30:80]])
    flux = data.flux.copy()
    flux[flagged] += 5.0e3 * np.random.default_rng(0).random(flux[flagged].shape)
    quality = data.quality.copy()
    quality[flagged] = 4096
    dirty = centroid.centroid_metrics(replace(data, flux=flux, quality=quality), event, cfg, frame)
    keep = np.ones(data.time.size, dtype=bool)
    keep[flagged] = False
    clean = replace(
        data,
        time=data.time[keep],
        flux=data.flux[keep],
        flux_err=data.flux_err[keep],
        quality=data.quality[keep],
    )
    reference = centroid.centroid_metrics(clean, event, cfg, frame)
    assert dirty == reference
    assert dirty["n_in"] == 65 - 10 and dirty["n_out"] == 516 - 50


def test_metrics_are_deterministic_and_leave_the_input_untouched(cfg: SoloConfig) -> None:
    data, event, frame = simulate(dip_source=1, depth=0.2)
    before = data.flux.copy()
    first = centroid.centroid_metrics(data, event, cfg, frame)
    second = centroid.centroid_metrics(data, event, cfg, frame)
    assert first == second
    np.testing.assert_array_equal(data.flux, before)


def test_the_difference_image_peak_snr_matches_the_analytic_white_noise_value(
    cfg: SoloConfig,
) -> None:
    depth, noise, flux = 0.01, 2.0, 2000.0
    amplitude = flux * depth * float(psf(11, 11, 5.0, 5.0)[5, 5])
    values = []
    for seed in range(12):
        data, event, frame = simulate(
            dip_source=0, depth=depth, noise=noise, neighbours=FAINT_NEIGHBOUR, seed=seed
        )
        metrics = centroid.centroid_metrics(data, event, cfg, frame)
        values.append(float(metrics["diff_peak_snr"]))
        n_in, n_blocks = int(metrics["n_in"]), int(metrics["n_blocks"])
    expected = amplitude / (noise * math.sqrt((1.0 + 1.0 / n_blocks) / n_in))
    assert float(np.median(values)) == pytest.approx(expected, rel=0.15)
    assert 0.7 * expected < min(values) and max(values) < 1.3 * expected


def test_shift_sigma_is_calibrated_end_to_end_on_events_without_a_signal(
    cfg: SoloConfig,
) -> None:
    values = []
    for seed in range(90):
        data, event, frame = simulate(dip_source=0, depth=0.0, neighbours=(), seed=seed)
        values.append(float(centroid.centroid_metrics(data, event, cfg, frame)["shift_sigma"]))
    assert float(np.mean(np.array(values) >= 2.0)) < 0.12
    assert float(np.mean(np.array(values) >= 3.0)) < 0.03
    assert float(np.median(values)) < 1.0


def test_events_near_the_start_or_a_gap_of_the_data_have_no_calibrated_baseline(
    cfg: SoloConfig,
) -> None:
    data, _, frame = simulate(dip_source=0, depth=0.01, neighbours=FAINT_NEIGHBOUR)
    early = make_event(float(data.time[300]), 2.15)
    out = centroid.centroid_metrics(data, early, cfg, frame)
    assert out["insufficient_data"] is True and out["insufficient_reason"] == "near_data_edge"
    assert float(out["gap_distance_d"]) < 1.0
    late = make_event(float(data.time[-300]), 2.15)
    assert centroid.centroid_metrics(data, late, cfg, frame)["insufficient_reason"] == (
        "near_data_edge"
    )
    longer, _, frame = simulate(n=6000, dip_source=0, depth=0.01, neighbours=FAINT_NEIGHBOUR)
    quality = longer.quality.copy()
    quality[2000:2800] = 4096
    gapped = replace(longer, quality=quality)
    near_gap = make_event(float(longer.time[3300]), 2.15)
    assert centroid.centroid_metrics(gapped, near_gap, cfg, frame)["insufficient_reason"] == (
        "near_data_edge"
    )
    far = make_event(float(longer.time[3900]), 2.15)
    ok = centroid.centroid_metrics(gapped, far, cfg, frame)
    assert "insufficient_data" not in ok and float(ok["gap_distance_d"]) > 1.4


def test_a_baseline_on_one_side_only_is_not_calibrated(cfg: SoloConfig) -> None:
    data, event, frame = simulate(dip_source=0, depth=0.01, neighbours=FAINT_NEIGHBOUR)
    duration_d = event.duration_h / 24.0
    offset = np.abs(data.time - event.t0)
    left = (data.time < event.t0) & (offset >= duration_d) & (offset <= 5.0 * duration_d)
    quality = data.quality.copy()
    quality[left] = 4096
    out = centroid.centroid_metrics(replace(data, quality=quality), event, cfg, frame)
    assert out["insufficient_data"] is True and out["insufficient_reason"] == "baseline_coverage"
    assert out["n_blocks_before"] == 0 and out["n_blocks_after"] == 4


def test_a_one_pixel_aperture_reports_no_shift_instead_of_a_zero_shift(cfg: SoloConfig) -> None:
    data, event, frame = simulate(dip_source=1, depth=0.2)
    single = np.zeros((11, 11), dtype=bool)
    single[5, 5] = True
    metrics = centroid.centroid_metrics(replace(data, aperture=single), event, cfg, frame)
    assert "insufficient_data" not in metrics
    assert metrics["aperture_n_pixels"] == 1
    assert metrics["shift_unavailable_reason"] == "few_pixels"
    for key in ("shift_px", "shift_sigma", "dx_px", "dy_px", "shift_sigma_white"):
        assert math.isnan(float(metrics[key])), key
    assert float(metrics["diff_offset_px"]) == pytest.approx(2.0, abs=0.25)
    assert float(metrics["diff_peak_snr"]) > 50.0
    assert metrics["diff_matches_target"] is False


def test_partial_in_transit_coverage_is_reported(cfg: SoloConfig) -> None:
    data, event, frame = simulate(dip_source=0, depth=0.01, neighbours=FAINT_NEIGHBOUR)
    in_mask, _ = centroid.transit_masks(data.time, data.quality, event.t0, event.duration_h)
    quality = data.quality.copy()
    quality[np.flatnonzero(in_mask)[:35]] = 4096
    metrics = centroid.centroid_metrics(replace(data, quality=quality), event, cfg, frame)
    assert metrics["n_in"] == 30
    assert float(metrics["n_in_expected"]) == pytest.approx(64.5)
    assert float(metrics["in_coverage_frac"]) == pytest.approx(30 / 64.5)


def add_dip(data: TpfData, event: EventRecord, centre_d: float, depth: float) -> TpfData:
    window = np.abs(data.time - centre_d) <= 0.5 * event.duration_h / 24.0
    flux = data.flux.copy()
    flux[window] -= depth * 2000.0 * psf(11, 11, 5.0, 5.0)[None]
    return replace(data, flux=flux)


def test_other_events_of_the_star_are_excluded_from_the_baseline(cfg: SoloConfig) -> None:
    data, event, frame = simulate(dip_source=0, depth=0.01, neighbours=FAINT_NEIGHBOUR)
    duration_d = event.duration_h / 24.0
    second = make_event(event.t0 + 3.0 * duration_d, event.duration_h)
    dented = add_dip(data, event, second.t0, 0.01)
    plain = centroid.centroid_metrics(dented, event, cfg, frame)
    cleaned = centroid.centroid_metrics(dented, event, cfg, frame, exclude=[second])
    reference = centroid.centroid_metrics(data, event, cfg, frame)
    assert cleaned["n_in"] == plain["n_in"]
    assert int(plain["n_out"]) - int(cleaned["n_out"]) > 100
    assert float(cleaned["diff_peak_snr"]) > 3.0 * float(plain["diff_peak_snr"])
    assert float(cleaned["diff_peak_snr"]) == pytest.approx(
        float(reference["diff_peak_snr"]), rel=0.25
    )
    assert centroid.centroid_metrics(dented, event, cfg, frame, exclude=[]) == plain
    untouched = centroid.centroid_metrics(
        data, event, cfg, frame, exclude=[make_event(9999.0, 2.0)]
    )
    assert untouched == reference
