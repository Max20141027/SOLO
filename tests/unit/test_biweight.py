from __future__ import annotations

import numpy as np
import pytest
from solo.config import SoloConfig
from solo.models import DetrendRecord, Interval, LightCurveRecord
from solo.stages.s2_detrend import (
    BiweightDetrender,
    detrend_lightcurve,
    get_detrender,
)

DEPTH_PPM = 1000.0
INGRESS_FRAC = 0.15
DURATIONS_H = [1.0, 4.0, 12.0, 24.0]
SIGMA_PPM = 200.0
N_DAYS = 27.0
CADENCE_S = 120.0
CADENCE_D = CADENCE_S / 86400.0
T_START = 1325.0
WHITE_SEED = 2

PIMEN_C_PERIOD_D = 6.2679
PIMEN_C_EPOCH_BTJD = 1325.504
PIMEN_T0 = PIMEN_C_EPOCH_BTJD + 0.5 * PIMEN_C_PERIOD_D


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


def _white_noise_lc(seed: int) -> LightCurveRecord:
    rng = np.random.default_rng(seed)
    n = round(N_DAYS / CADENCE_D)
    time = T_START + CADENCE_D * np.arange(n)
    flux = 1.0 + rng.normal(0.0, SIGMA_PPM * 1e-6, n)
    return LightCurveRecord(
        tic_id=1,
        sector=1,
        author="synthetic",
        cadence_s=CADENCE_S,
        flux_column="pdcsap_flux",
        time=time,
        flux=flux,
        flux_err=np.full(n, SIGMA_PPM * 1e-6),
        quality=np.zeros(n, dtype=np.int32),
        usable=np.ones(n, dtype=bool),
        segments=[Interval(start=float(time[0]), end=float(time[-1]), kind="segment")],
    )


def _inject(lc: LightCurveRecord, t0: float, duration_h: float) -> LightCurveRecord:
    flux = lc.flux * (1.0 - DEPTH_PPM * 1e-6 * _trapezoid(lc.time - t0, duration_h, INGRESS_FRAC))
    return lc.model_copy(update={"flux": flux})


def _recovered_fraction(
    det: DetrendRecord, time: np.ndarray, t0: float, duration_h: float
) -> float:
    d = duration_h / 24.0
    dt = np.abs(time - t0)
    inside = det.usable & (dt < 0.4 * d)
    outside = det.usable & (dt > 0.75 * d)
    assert inside.sum() >= 3, "too few usable in-transit cadences"
    depth = (np.median(det.flux_flat[outside]) - np.median(det.flux_flat[inside])) * 1e6
    return float(depth / DEPTH_PPM)


def _run_case(
    lc: LightCurveRecord, cfg: SoloConfig, t0: float, duration_h: float, label: str
) -> tuple[float, float]:
    d = duration_h / 24.0
    window = _window_d(duration_h)
    mask = np.abs(lc.time - t0) < 0.75 * d
    det_masked = detrend_lightcurve(lc, cfg, transit_mask=mask, window_d=window)
    det_first = detrend_lightcurve(lc, cfg, window_d=window)
    masked = _recovered_fraction(det_masked, lc.time, t0, duration_h)
    first = _recovered_fraction(det_first, lc.time, t0, duration_h)
    print(
        f"[C4 biweight {label}] duration {duration_h:4.1f} h window {window:.2f} d: "
        f"masked {masked:.3f}  first-pass (unmasked) {first:.3f}"
    )
    assert det_masked.method == "biweight"
    assert det_masked.params["window_d"] == pytest.approx(window)
    assert det_masked.transit_mask.sum() == mask.sum()
    return masked, first


@pytest.mark.parametrize("duration_h", DURATIONS_H)
def test_c4_white_noise(cfg: SoloConfig, duration_h: float) -> None:
    lc = _inject(_white_noise_lc(WHITE_SEED), T_START + N_DAYS / 2.0, duration_h)
    masked, first = _run_case(lc, cfg, T_START + N_DAYS / 2.0, duration_h, "white")
    assert masked >= 0.90
    if duration_h <= 12.0:
        assert first >= 0.50


@pytest.mark.parametrize("duration_h", DURATIONS_H)
def test_c4_pimen(cfg: SoloConfig, request: pytest.FixtureRequest, duration_h: float) -> None:
    pytest.importorskip("solo.stages.s1_ingest")
    lc: LightCurveRecord = request.getfixturevalue("pimen_lc")
    d = duration_h / 24.0
    if (lc.usable & (np.abs(lc.time - PIMEN_T0) < 0.4 * d)).sum() < 3:
        pytest.skip("Pi Mensae fixture has no usable cadences at the injection epoch")
    lc = _inject(lc, PIMEN_T0, duration_h)
    masked, first = _run_case(lc, cfg, PIMEN_T0, duration_h, "pimen")
    assert masked >= 0.90
    if duration_h <= 12.0:
        assert first >= 0.50


def test_record_contents(cfg: SoloConfig) -> None:
    lc = _white_noise_lc(seed=5)
    det = detrend_lightcurve(lc, cfg)
    n = lc.time.size
    assert det.trend.shape == det.flux_flat.shape == det.usable.shape == (n,)
    assert det.transit_mask.shape == (n,) and not det.transit_mask.any()
    assert det.params["method"] == "biweight"
    assert det.params["window_d"] == pytest.approx(cfg.detrend.biweight.window_d)
    assert det.params["cval"] == pytest.approx(cfg.detrend.biweight.cval)
    assert set(det.cdpp_ppm) == {str(float(ts)) for ts in cfg.detrend.cdpp_timescales_h}
    assert all(np.isfinite(v) for v in det.cdpp_ppm.values())
    assert abs(det.point_scatter_ppm - SIGMA_PPM) / SIGMA_PPM < 0.10
    assert det.red_noise_beta is not None and 1.0 <= det.red_noise_beta < 1.3
    assert np.isfinite(det.trend[lc.usable]).all()
    assert np.array_equal(det.usable, lc.usable & np.isfinite(det.flux_flat))
    assert abs(np.nanmedian(det.flux_flat) - 1.0) < 20e-6


def test_trend_is_nan_outside_segments_and_inside_data_gaps(cfg: SoloConfig) -> None:
    lc = _white_noise_lc(seed=6)
    time = lc.time
    gap = (time > T_START + 12.0) & (time < T_START + 14.0)
    flux = lc.flux.copy()
    flux[gap] = np.nan
    usable = lc.usable & ~gap
    i_first, i_last = np.flatnonzero(gap)[[0, -1]]
    segments = [
        Interval(start=float(time[0]), end=float(time[i_first - 1]), kind="segment"),
        Interval(start=float(time[i_last + 1]), end=float(time[-1]), kind="segment"),
    ]
    lc2 = lc.model_copy(update={"flux": flux, "usable": usable, "segments": segments})
    det = detrend_lightcurve(lc2, cfg)
    assert np.isnan(det.trend[gap]).all()
    assert np.isnan(det.flux_flat[gap]).all()
    assert not det.usable[gap].any()
    assert np.isfinite(det.trend[usable]).all()

    lc3 = lc2.model_copy(
        update={"segments": [Interval(start=float(time[0]), end=float(time[-1]), kind="segment")]}
    )
    det3 = detrend_lightcurve(lc3, cfg)
    assert np.isnan(det3.trend[gap]).all()
    assert np.isfinite(det3.trend[usable]).all()


def test_masked_cadences_get_an_interpolated_trend(cfg: SoloConfig) -> None:
    lc = _white_noise_lc(seed=6)
    t0 = T_START + 10.0
    mask = np.abs(lc.time - t0) < 1.0
    det = detrend_lightcurve(lc, cfg, transit_mask=mask, window_d=3.0)
    assert np.isfinite(det.trend[mask]).all()
    assert det.usable[mask].all()
    assert abs(np.median(det.trend[mask]) - 1.0) < 100e-6


def test_masked_segment_edge_keeps_a_trend(cfg: SoloConfig) -> None:
    lc = _white_noise_lc(seed=6)
    mask = lc.time < T_START + 0.3
    det = detrend_lightcurve(lc, cfg, transit_mask=mask)
    assert np.isfinite(det.trend[mask]).all()
    first_fit = np.flatnonzero(~mask)[0]
    assert np.allclose(det.trend[mask], det.trend[first_fit])


def test_edge_cutoff_blanks_segment_edges(cfg: SoloConfig) -> None:
    lc = _white_noise_lc(seed=6)
    cfg2 = cfg.model_copy(deep=True)
    cfg2.detrend.biweight.edge_cutoff_d = 0.1
    det = detrend_lightcurve(lc, cfg2)
    edge = (lc.time < T_START + 0.1) | (lc.time > lc.time[-1] - 0.1)
    assert np.isnan(det.trend[edge]).all()
    assert np.isfinite(det.trend[~edge]).all()
    assert not det.usable[edge].any()


def test_too_few_fit_cadences_gives_nan_trend(cfg: SoloConfig) -> None:
    lc = _white_noise_lc(seed=6)
    usable = np.zeros(lc.time.size, dtype=bool)
    usable[100] = True
    lc2 = lc.model_copy(update={"usable": usable})
    det = detrend_lightcurve(lc2, cfg)
    assert np.isnan(det.trend).all()
    assert not det.usable.any()
    assert det.red_noise_beta is None


def test_transit_mask_shape_is_validated(cfg: SoloConfig) -> None:
    lc = _white_noise_lc(seed=6)
    with pytest.raises(ValueError):
        detrend_lightcurve(lc, cfg, transit_mask=np.zeros(3, dtype=bool))


def test_nan_window_d_is_rejected_like_zero_or_negative(cfg: SoloConfig) -> None:
    lc = _white_noise_lc(seed=6)
    with pytest.raises(ValueError, match="window_d must be positive"):
        detrend_lightcurve(lc, cfg, window_d=float("nan"))
    with pytest.raises(ValueError, match="window_d must be positive"):
        detrend_lightcurve(lc, cfg, window_d=0.0)
    with pytest.raises(ValueError, match="window_d must be positive"):
        detrend_lightcurve(lc, cfg, window_d=-1.0)


def test_cdpp_ppm_dict_omits_undefined_timescales_instead_of_storing_nan(
    cfg: SoloConfig,
) -> None:
    lc = _white_noise_lc(seed=6)
    usable = np.zeros(lc.time.size, dtype=bool)
    usable[100] = True
    lc2 = lc.model_copy(update={"usable": usable})
    det = detrend_lightcurve(lc2, cfg)
    assert det.cdpp_ppm == {}
    assert det.red_noise_beta is None
    import json

    def _reject_nan(_: str) -> float:
        raise ValueError("non-standard JSON constant")

    dumped = json.dumps(det.cdpp_ppm)
    json.loads(dumped, parse_constant=_reject_nan)


def test_detrend_lightcurve_passes_segments_into_the_noise_summaries(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    import solo.stages.s2_detrend.base as base_mod

    lc = _white_noise_lc(seed=6)
    seen_cdpp: list[object] = []
    seen_beta: list[object] = []
    real_cdpp = base_mod.cdpp_ppm
    real_beta = base_mod.red_noise_beta

    def fake_cdpp(*args: object, **kwargs: object) -> float:
        seen_cdpp.append(kwargs.get("segments"))
        return real_cdpp(*args, **kwargs)  # type: ignore[arg-type]

    def fake_beta(*args: object, **kwargs: object) -> float:
        seen_beta.append(kwargs.get("segments"))
        return real_beta(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(base_mod, "cdpp_ppm", fake_cdpp)
    monkeypatch.setattr(base_mod, "red_noise_beta", fake_beta)

    base_mod.detrend_lightcurve(lc, cfg)

    assert seen_cdpp and all(s == lc.segments for s in seen_cdpp)
    assert seen_beta and all(s == lc.segments for s in seen_beta)


def test_get_detrender(cfg: SoloConfig) -> None:
    det = get_detrender(cfg)
    assert isinstance(det, BiweightDetrender)
    assert det.name == "biweight"
    assert det.params() == {
        "edge_cutoff_d": cfg.detrend.biweight.edge_cutoff_d,
        "break_tolerance_d": cfg.detrend.biweight.break_tolerance_d,
        "cval": cfg.detrend.biweight.cval,
    }
    from solo.stages.s2_detrend.gp import GPDetrender

    gp_det = get_detrender(cfg, "gp")
    assert isinstance(gp_det, GPDetrender)
    assert gp_det.name == "gp"
    with pytest.raises(ValueError):
        get_detrender(cfg, "spline")
