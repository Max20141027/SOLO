from __future__ import annotations

import numpy as np
from astropy.wcs import WCS
from solo.config import SoloConfig
from solo.data.tpf import TpfData
from solo.models import DetrendRecord, EventRecord, LightCurveRecord, TargetRecord
from solo.stages.s4_vetting.blur import SATURATION_ES, blur_metrics
from solo.stages.s4_vetting.context import VetContext
from solo.stages.s4_vetting.tier2 import TEST_BLUR, pixel_blur

RA0 = 80.0
DEC0 = -30.0
PIXEL_SCALE = 21.0
CADENCE_D = 120.0 / 86400.0
SIZE = 11
CENTRE = 5.0


def _wcs() -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crpix = [CENTRE + 1.0, CENTRE + 1.0]
    wcs.wcs.crval = [RA0, DEC0]
    wcs.wcs.cdelt = [-PIXEL_SCALE / 3600.0, PIXEL_SCALE / 3600.0]
    wcs.wcs.cunit = ["deg", "deg"]
    return wcs


def _event(t0: float, duration_h: float) -> EventRecord:
    return EventRecord(
        event_id="1-S002-01",
        tic_id=1,
        sector=2,
        t0=t0,
        duration_h=duration_h,
        depth_ppm=5000.0,
        depth_err_ppm=100.0,
        snr_white=10.0,
        snr_emp=9.0,
        dlogl=50.0,
        template_family="box",
        ingress_frac=0.0,
        coverage_frac=1.0,
        rank_in_star=1,
    )


def _stamp(
    *,
    kind: str,
    n: int = 5000,
    flux: float = 5000.0,
    depth: float = 0.005,
    widen: float = 1.15,
    duration_h: float = 3.0,
    noise: float = 5.0,
    seed: int = 1,
) -> tuple[TpfData, EventRecord]:
    rng = np.random.default_rng(seed)
    time = 1354.0 + CADENCE_D * np.arange(n)
    t0 = float(time[n // 2])
    inside = np.abs(time - t0) <= 0.5 * duration_h / 24.0
    sigma = np.full(n, 1.0)
    amplitude = np.full(n, flux)
    if kind == "dimming":
        amplitude = flux * (1.0 - depth * inside)
    elif kind == "blur":
        sigma = np.where(inside, widen, 1.0)
    ys, xs = np.mgrid[0:SIZE, 0:SIZE]
    r2 = (xs - CENTRE) ** 2 + (ys - CENTRE) ** 2
    profile = np.exp(-r2[None] / (2.0 * sigma[:, None, None] ** 2))
    profile /= profile.sum(axis=(1, 2))[:, None, None]
    cube = amplitude[:, None, None] * profile + 20.0 + rng.normal(0.0, noise, (n, SIZE, SIZE))
    aperture = r2 <= 2.5**2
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
        wcs=_wcs(),
        ra_deg=RA0,
        dec_deg=DEC0,
        pixel_scale_arcsec=PIXEL_SCALE,
    )
    return data, _event(t0, duration_h)


def _ctx(cfg: SoloConfig, event: EventRecord, tpf: TpfData) -> VetContext:
    n = tpf.time.size
    lc = LightCurveRecord(
        tic_id=1,
        sector=2,
        author="SPOC",
        cadence_s=120.0,
        flux_column="pdcsap_flux",
        time=np.asarray(tpf.time, dtype=np.float64),
        flux=np.ones(n),
        flux_err=np.full(n, 1e-4),
        quality=np.zeros(n, dtype=np.int32),
        usable=np.ones(n, dtype=bool),
    )
    det = DetrendRecord(
        tic_id=1,
        sector=2,
        method="stub",
        trend=np.ones(n),
        flux_flat=np.ones(n),
        usable=np.ones(n, dtype=bool),
        transit_mask=np.zeros(n, dtype=bool),
        point_scatter_ppm=0.0,
    )
    target = TargetRecord(tic_id=1, ra_deg=RA0, dec_deg=DEC0)
    return VetContext(
        event=event, lc=lc, det=det, target=target, cfg=cfg, star_events=[event], detrends=[det]
    )


def test_a_star_shaped_dimming_passes(cfg: SoloConfig) -> None:
    tpf, event = _stamp(kind="dimming")
    result = pixel_blur(_ctx(cfg, event, tpf), tpf, seed=2)
    assert result.test == TEST_BLUR and result.status == "pass", result.note
    assert result.metrics["dim_z"] >= cfg.vetting.blur.dimming_min_sigma
    assert abs(result.metrics["blur_z"]) < cfg.vetting.blur.blur_uncertain_sigma


def test_a_blurred_image_with_the_flux_conserved_fails(cfg: SoloConfig) -> None:
    tpf, event = _stamp(kind="blur")
    result = pixel_blur(_ctx(cfg, event, tpf), tpf, seed=2)
    assert result.status == "fail", result.note
    assert result.metrics["blur_z"] >= cfg.vetting.blur.blur_fail_sigma
    assert result.metrics["blur_share"] >= cfg.vetting.blur.blur_fail_fraction
    assert result.metrics["dim_z"] < cfg.vetting.blur.dimming_min_sigma
    assert result.metrics["concentration_z"] < 0.0
    assert "blurred rather than dimmed" in result.note


def test_a_saturated_star_and_a_missing_stamp_are_not_judged(cfg: SoloConfig) -> None:
    tpf, event = _stamp(kind="dimming", flux=SATURATION_ES * 40.0)
    result = pixel_blur(_ctx(cfg, event, tpf), tpf, seed=2)
    assert result.status == "uncertain" and "saturated" in result.note
    none = pixel_blur(_ctx(cfg, event, tpf), None)
    assert none.status == "not_run"
    cfg.vetting.blur.enabled = False
    off = pixel_blur(_ctx(cfg, event, tpf), tpf)
    assert off.status == "not_run" and "switched off" in off.note


def test_metrics_report_insufficient_data_near_the_edge(cfg: SoloConfig) -> None:
    tpf, event = _stamp(kind="dimming", n=800)
    found = blur_metrics(tpf, event.model_copy(update={"t0": float(tpf.time[30])}), cfg)
    assert found.insufficient
    result = pixel_blur(_ctx(cfg, event, tpf), tpf.__class__(**{**tpf.__dict__, "sector": 3}))
    assert result.status == "not_run"


def _moved_stamp(
    shift_px: float = 0.8, n: int = 5000, seed: int = 4
) -> tuple[TpfData, EventRecord]:
    rng = np.random.default_rng(seed)
    time = 1354.0 + CADENCE_D * np.arange(n)
    t0 = float(time[n // 2])
    inside = np.abs(time - t0) <= 0.5 * 3.0 / 24.0
    ys, xs = np.mgrid[0:SIZE, 0:SIZE]
    offset = np.where(inside, shift_px, 0.0)
    r2 = (xs[None] - CENTRE - offset[:, None, None]) ** 2 + (ys[None] - CENTRE) ** 2
    profile = np.exp(-r2 / 2.0)
    profile /= profile.sum(axis=(1, 2))[:, None, None]
    cube = 5000.0 * profile + 20.0 + rng.normal(0.0, 5.0, (n, SIZE, SIZE))
    aperture = (xs - CENTRE) ** 2 + (ys - CENTRE) ** 2 <= 1.5**2
    data = TpfData(
        tic_id=1,
        sector=2,
        camera=1,
        ccd=1,
        time=time,
        flux=cube,
        flux_err=np.full_like(cube, 5.0),
        quality=np.zeros(n, dtype=np.int32),
        aperture=aperture,
        wcs=_wcs(),
        ra_deg=RA0,
        dec_deg=DEC0,
        pixel_scale_arcsec=PIXEL_SCALE,
    )
    return data, _event(t0, 3.0)


def test_light_that_moves_out_of_the_aperture_fails(cfg: SoloConfig) -> None:
    tpf, event = _moved_stamp()
    result = pixel_blur(_ctx(cfg, event, tpf), tpf, seed=2)
    assert result.status == "fail", result.note
    assert "image moved" in result.note
    assert result.metrics["moved_share"] >= cfg.vetting.blur.moved_fail_share
    assert result.metrics["outside_z"] >= cfg.vetting.blur.moved_fail_sigma


def test_the_blur_box_is_centred_on_the_target_not_the_brightest_pixel(cfg: SoloConfig) -> None:
    tpf, event = _stamp(kind="dimming")
    tpf.flux[:, int(CENTRE) + 3, int(CENTRE)] += 30000.0
    found = blur_metrics(tpf, event, cfg, seed=2)
    assert found.values["box_row"] == int(CENTRE) - cfg.vetting.blur.box_half_px
    assert found.values["box_col"] == int(CENTRE) - cfg.vetting.blur.box_half_px
    assert abs(float(found.values["target_row"]) - CENTRE) < 0.01
    assert abs(float(found.values["target_col"]) - CENTRE) < 0.01


def test_a_brightening_neighbour_is_not_called_moved_light(cfg: SoloConfig) -> None:
    tpf, event = _stamp(kind="dimming")
    inside = np.abs(tpf.time - event.t0) <= 0.5 * 3.0 / 24.0
    tpf.flux[inside, 1, 9] += 400.0
    result = pixel_blur(_ctx(cfg, event, tpf), tpf, seed=2)
    assert "image moved" not in result.note
    assert result.metrics["moved_share"] > cfg.vetting.blur.moved_max_share
