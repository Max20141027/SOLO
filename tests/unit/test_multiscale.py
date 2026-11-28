from __future__ import annotations

import numpy as np
import pytest
from solo.config import SoloConfig
from solo.models import Interval, LightCurveRecord
from solo.stages.s2_detrend.multiscale import band_index_for_duration, detrend_multiscale

N_DAYS = 10.0
CADENCE_S = 120.0
CADENCE_D = CADENCE_S / 86400.0
T_START = 1325.0


def _white_noise_lc(seed: int = 0) -> LightCurveRecord:
    rng = np.random.default_rng(seed)
    n = round(N_DAYS / CADENCE_D)
    time = T_START + CADENCE_D * np.arange(n)
    flux = 1.0 + rng.normal(0.0, 200e-6, n)
    return LightCurveRecord(
        tic_id=1,
        sector=1,
        author="synthetic",
        cadence_s=CADENCE_S,
        flux_column="pdcsap_flux",
        time=time,
        flux=flux,
        flux_err=np.full(n, 200e-6),
        quality=np.zeros(n, dtype=np.int32),
        usable=np.ones(n, dtype=bool),
        segments=[Interval(start=float(time[0]), end=float(time[-1]), kind="segment")],
    )


def test_multiscale_three_bands_default(cfg: SoloConfig) -> None:
    cfg2 = cfg.model_copy(deep=True)
    cfg2.detrend.multiscale = True
    lc = _white_noise_lc()
    records = detrend_multiscale(lc, cfg2)

    assert len(records) == 3 == len(cfg2.detrend.scale_bands_h)
    for rec, band, window in zip(
        records, cfg2.detrend.scale_bands_h, cfg2.detrend.scale_windows_d, strict=True
    ):
        assert rec.scale_band_h == tuple(band)
        assert rec.params["window_d"] == pytest.approx(window)
        assert rec.iteration == 0
        assert rec.trend.shape == lc.time.shape


def test_multiscale_forwards_mask_and_iteration(cfg: SoloConfig) -> None:
    cfg2 = cfg.model_copy(deep=True)
    cfg2.detrend.multiscale = True
    lc = _white_noise_lc(seed=1)
    mask = np.abs(lc.time - (T_START + N_DAYS / 2.0)) < 0.3
    records = detrend_multiscale(lc, cfg2, transit_mask=mask, iteration=2)
    for rec in records:
        assert rec.iteration == 2
        assert np.array_equal(rec.transit_mask, mask)


def test_multiscale_false_single_record(cfg: SoloConfig) -> None:
    cfg.detrend.multiscale = False
    lc = _white_noise_lc(seed=2)
    records = detrend_multiscale(lc, cfg)
    assert len(records) == 1
    rec = records[0]
    assert rec.scale_band_h is None
    assert rec.params["window_d"] == pytest.approx(cfg.detrend.biweight.window_d)


@pytest.mark.parametrize(
    "duration_h, expected_index",
    [
        (0.1, 0),
        (0.5, 0),
        (2.0, 0),
        (3.999, 0),
        (4.0, 1),
        (8.0, 1),
        (11.999, 1),
        (12.0, 2),
        (20.0, 2),
        (30.0, 2),
        (100.0, 2),
    ],
)
def test_band_index_for_duration_default_bands(
    cfg: SoloConfig, duration_h: float, expected_index: int
) -> None:
    assert band_index_for_duration(duration_h, cfg) == expected_index


def test_band_index_for_duration_no_bands(cfg: SoloConfig) -> None:
    cfg2 = cfg.model_copy(deep=True)
    cfg2.detrend.scale_bands_h = []
    cfg2.detrend.scale_windows_d = []
    with pytest.raises(ValueError):
        band_index_for_duration(5.0, cfg2)
