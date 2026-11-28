from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from astropy.wcs import WCS
from solo.config import SoloConfig
from solo.data.tpf import TpfData
from solo.models import DetrendRecord, EventRecord, LightCurveRecord, TargetRecord, VettingResult
from solo.stages.s4_vetting import context, tier2
from solo.stages.s4_vetting.centroid import centroid_metrics
from solo.stages.s4_vetting.context import VetContext, detrend_for_event, event_window_mask

RA0 = 80.0
DEC0 = -30.0
PIXEL_SCALE = 21.0
CADENCE_D = 2.0 / 1440.0
TARGET_ID = 5_123_456_789_012_345_678
NEIGHBOUR_ID = 5_123_456_789_012_345_999
FAINT_NEIGHBOUR = ((8.0, 2.0, 100.0),)
NULL_KEYS = {
    "null_shift_sigma_pct",
    "null_shift_sigma_median",
    "null_diff_offset_px_median",
    "null_n",
    "null_diff_peak_snr_pct",
}
THRESHOLD_KEYS = {
    "shift_sigma_fail",
    "shift_sigma_uncertain",
    "diff_offset_px_fail",
    "diff_fail_snr",
    "diff_fail_offset_px",
    "min_diff_peak_snr",
    "min_in_cadences",
    "min_out_cadences",
    "min_in_coverage_frac",
    "null_trials",
    "null_percentile",
    "null_shift_sigma_pct",
    "effective_shift_sigma_fail",
    "effective_shift_sigma_uncertain",
    "null_diff_peak_snr_pct",
    "effective_diff_fail_snr",
}


def make_wcs(target: tuple[float, float]) -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crpix = [target[0] + 1.0, target[1] + 1.0]
    wcs.wcs.crval = [RA0, DEC0]
    wcs.wcs.cdelt = [-PIXEL_SCALE / 3600.0, PIXEL_SCALE / 3600.0]
    wcs.wcs.cunit = ["deg", "deg"]
    return wcs


def make_event(t0: float, duration_h: float, tic_id: int = 1, sector: int = 2) -> EventRecord:
    return EventRecord(
        event_id=f"{tic_id}-S{sector:03d}-01",
        tic_id=tic_id,
        sector=sector,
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


def stamp(
    *,
    n: int = 6000,
    size: int = 11,
    target: tuple[float, float] = (5.0, 5.0),
    target_flux: float = 2000.0,
    neighbours: tuple[tuple[float, float, float], ...] = ((7.0, 5.0, 800.0),),
    dip_source: int = 0,
    depth: float = 0.01,
    duration_h: float = 2.15,
    noise: float = 2.0,
    jitter_px: float = 0.0,
    seed: int = 1,
) -> tuple[TpfData, EventRecord, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    time = 1354.0 + CADENCE_D * np.arange(n)
    t0 = float(time[n // 2])
    in_transit = np.abs(time - t0) <= 0.5 * duration_h / 24.0
    jitter_x = np.zeros(n)
    jitter_y = np.zeros(n)
    if jitter_px > 0.0:
        kernel = np.ones(60) / 60.0
        for target_axis in (jitter_x, jitter_y):
            smooth = np.convolve(rng.normal(0.0, 1.0, n), kernel, mode="same")
            target_axis[:] = jitter_px * smooth / smooth.std()
    sigma = 1.5 / 2.3548
    ys, xs = np.mgrid[0:size, 0:size]
    sources = [(target[0], target[1], target_flux), *neighbours]
    cube = np.zeros((n, size, size))
    for index, (col, row, flux) in enumerate(sources):
        amplitude = flux * (1.0 - depth * in_transit) if index == dip_source else np.full(n, flux)
        dx = xs[None] - col - jitter_x[:, None, None]
        dy = ys[None] - row - jitter_y[:, None, None]
        profile = np.exp(-(dx**2 + dy**2) / (2 * sigma**2)) / (2 * np.pi * sigma**2)
        cube += amplitude[:, None, None] * profile
    cube += rng.normal(0.0, noise, cube.shape)
    aperture = np.zeros((size, size), dtype=bool)
    aperture[int(target[1]) - 1 : int(target[1]) + 2, int(target[0]) - 1 : int(target[0]) + 2] = (
        True
    )
    wcs = make_wcs(target)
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


def make_ctx(
    cfg: SoloConfig,
    event: EventRecord,
    star_events: list[EventRecord] | None = None,
) -> VetContext:
    n = 50
    time = event.t0 + CADENCE_D * np.arange(n)
    lc = LightCurveRecord(
        tic_id=event.tic_id,
        sector=event.sector,
        author="SPOC",
        cadence_s=120.0,
        flux_column="pdcsap_flux",
        time=time,
        flux=np.ones(n),
        flux_err=np.full(n, 1e-3),
        quality=np.zeros(n, dtype=np.int32),
        usable=np.ones(n, dtype=bool),
    )
    det = DetrendRecord(
        tic_id=event.tic_id,
        sector=event.sector,
        method="biweight",
        trend=np.ones(n),
        flux_flat=np.ones(n),
        usable=np.ones(n, dtype=bool),
        transit_mask=np.zeros(n, dtype=bool),
        point_scatter_ppm=100.0,
    )
    return VetContext(
        event=event,
        lc=lc,
        det=det,
        target=TargetRecord(tic_id=event.tic_id),
        cfg=cfg,
        star_events=list(star_events or []),
    )


def finite_numbers(result: VettingResult) -> list[float]:
    return [
        float(v)
        for v in result.metrics.values()
        if isinstance(v, int | float) and not isinstance(v, bool)
    ]


def crafted(
    monkeypatch: pytest.MonkeyPatch,
    *,
    shift_sigma: float,
    offset_px: float,
    peak_snr: float,
    null_pct: float,
    null_snr: float = float("nan"),
    coverage: float = 1.0,
) -> None:
    def fake_metrics(*args: Any, **kwargs: Any) -> dict[str, float | int | bool | str | None]:
        return {
            "n_in": 60,
            "n_out": 400,
            "shift_px": 0.1,
            "shift_sigma": shift_sigma,
            "dx_px": 0.1,
            "dy_px": 0.0,
            "diff_col": 5.0,
            "diff_row": 5.0,
            "diff_peak_snr": peak_snr,
            "diff_offset_px": offset_px,
            "diff_offset_arcsec": offset_px * PIXEL_SCALE,
            "nearest_source_id": None,
            "nearest_source_sep_arcsec": None,
            "diff_matches_target": offset_px <= 1.0,
            "aperture_n_pixels": 9,
            "in_coverage_frac": coverage,
        }

    def fake_null(*args: Any, **kwargs: Any) -> dict[str, float]:
        return {
            "null_shift_sigma_pct": null_pct,
            "null_shift_sigma_median": 1.0,
            "null_diff_offset_px_median": 3.0,
            "null_n": 20.0 if math.isfinite(null_pct) else 0.0,
            "null_diff_peak_snr_pct": null_snr,
        }

    monkeypatch.setattr(tier2, "centroid_metrics", fake_metrics)
    monkeypatch.setattr(tier2, "centroid_null", fake_null)


def test_without_a_tpf_the_test_is_not_run(cfg: SoloConfig) -> None:
    _, event, _ = stamp(n=50)
    result = tier2.centroid(make_ctx(cfg, event), None)
    assert result.status == "not_run" and result.note == "no TPF"
    assert (result.tier, result.test, result.test_version) == (2, "centroid", "1")
    assert (result.event_id, result.tic_id, result.sector) == (event.event_id, 1, 2)
    assert result.thresholds["shift_sigma_fail"] == cfg.vetting.centroid.shift_sigma_fail


def test_a_transit_on_the_target_passes(cfg: SoloConfig) -> None:
    data, event, frame = stamp(dip_source=0, neighbours=FAINT_NEIGHBOUR, seed=3)
    result = tier2.centroid(make_ctx(cfg, event), data, frame)
    assert result.status == "pass", result.note
    assert (result.tier, result.test) == (2, "centroid")
    assert float(result.metrics["shift_sigma"] or 0.0) < 2.0
    assert result.metrics["diff_matches_target"] is True
    assert result.metrics["nearest_source_id"] == TARGET_ID
    assert set(result.metrics) >= NULL_KEYS
    assert result.metrics["null_n"] == cfg.vetting.centroid.null_trials
    assert set(result.thresholds) == THRESHOLD_KEYS
    assert result.note and "\n" not in result.note and "*" not in result.note
    assert all(math.isfinite(v) for v in finite_numbers(result))


def test_a_transit_on_a_neighbour_fails_and_names_the_source(cfg: SoloConfig) -> None:
    data, event, frame = stamp(dip_source=1, depth=0.2, seed=2)
    result = tier2.centroid(make_ctx(cfg, event), data, frame)
    assert result.status == "fail", result.note
    assert float(result.metrics["shift_sigma"] or 0.0) > 4.0
    assert float(result.metrics["shift_sigma_white"] or 0.0) > 10.0
    assert float(result.metrics["diff_offset_px"] or 0.0) > 1.5
    assert result.metrics["diff_matches_target"] is False
    assert result.metrics["nearest_source_id"] == NEIGHBOUR_ID
    assert float(result.thresholds["effective_shift_sigma_fail"] or 0.0) >= 3.0
    assert "off the target" in result.note


def test_a_strongly_off_target_difference_image_fails_without_an_aperture_shift(
    cfg: SoloConfig,
) -> None:
    far = ((9.0, 5.0, 800.0),)
    data, event, frame = stamp(dip_source=1, depth=0.5, neighbours=far, seed=3)
    result = tier2.centroid(make_ctx(cfg, event), data, frame)
    assert result.status == "fail", result.note
    assert float(result.metrics["shift_sigma"] or 0.0) < 1.0
    assert float(result.metrics["diff_offset_px"] or 0.0) == pytest.approx(4.0, abs=0.3)
    assert float(result.metrics["diff_peak_snr"] or 0.0) >= cfg.vetting.centroid.diff_fail_snr
    assert "strongly off the target" in result.note
    cfg.vetting.centroid.diff_fail_offset_px = 6.0
    assert tier2.centroid(make_ctx(cfg, event), data, frame).status == "uncertain"


def test_a_one_pixel_aperture_still_fails_a_clear_off_target_signal(cfg: SoloConfig) -> None:
    far = ((8.0, 5.0, 800.0),)
    data, event, frame = stamp(dip_source=1, depth=0.3, neighbours=far, seed=3)
    single = np.zeros(data.aperture.shape, dtype=bool)
    single[5, 5] = True
    result = tier2.centroid(make_ctx(cfg, event), replace(data, aperture=single), frame)
    assert result.status == "fail", result.note
    assert result.metrics["shift_sigma"] is None and result.metrics["shift_px"] is None
    assert result.metrics["shift_unavailable_reason"] == "few_pixels"
    quiet, quiet_event, quiet_frame = stamp(dip_source=0, neighbours=FAINT_NEIGHBOUR, seed=3)
    on_target = tier2.centroid(
        make_ctx(cfg, quiet_event), replace(quiet, aperture=single), quiet_frame
    )
    assert on_target.status == "uncertain" and "unavailable" in on_target.note
    assert VettingResult.model_validate_json(on_target.model_dump_json()) == on_target


def test_every_centroid_metric_is_kept_next_to_the_null_numbers(cfg: SoloConfig) -> None:
    data, event, frame = stamp(dip_source=0, neighbours=FAINT_NEIGHBOUR, seed=3)
    raw = centroid_metrics(data, event, cfg, frame)
    result = tier2.centroid(make_ctx(cfg, event), data, frame)
    for key, value in raw.items():
        assert result.metrics[key] == value
    assert set(result.metrics) == set(raw) | NULL_KEYS


@pytest.mark.parametrize(
    ("shift_sigma", "offset_px", "peak_snr", "null_pct", "expected"),
    [
        (10.0, 2.0, 20.0, 2.0, "fail"),
        (10.0, 0.3, 20.0, 2.0, "uncertain"),
        (1.0, 2.0, 20.0, 2.0, "fail"),
        (1.0, 2.0, 10.0, 2.0, "fail"),
        (1.0, 2.0, 9.99, 2.0, "uncertain"),
        (1.0, 1.99, 50.0, 2.0, "uncertain"),
        (10.0, 2.0, 3.0, 2.0, "uncertain"),
        (1.0, 0.3, 3.0, 5.0, "uncertain"),
        (1.0, 0.3, 20.0, 2.0, "pass"),
        (1.9, 0.3, 20.0, 2.0, "pass"),
        (2.0, 0.3, 20.0, 1.0, "uncertain"),
        (2.5, 0.3, 20.0, 5.0, "pass"),
        (4.9, 0.3, 20.0, 5.0, "pass"),
        (5.1, 0.3, 20.0, 5.0, "uncertain"),
        (1.5, 0.3, 20.0, 1.0, "pass"),
        (6.0, 1.5, 20.0, 8.0, "uncertain"),
        (9.0, 1.5, 20.0, 8.0, "fail"),
        (3.0, 1.5, 20.0, 2.0, "uncertain"),
        (3.01, 1.5, 20.0, 2.0, "fail"),
        (10.0, 1.0, 20.0, 2.0, "uncertain"),
        (10.0, 1.01, 20.0, 2.0, "fail"),
        (10.0, 1.5, 5.0, 2.0, "fail"),
        (10.0, 1.5, 4.99, 2.0, "uncertain"),
        (10.0, 1.5, 20.0, float("nan"), "fail"),
        (1.0, 0.3, 20.0, float("nan"), "pass"),
        (2.0, 0.3, 20.0, float("nan"), "uncertain"),
    ],
)
def test_decision_table(
    cfg: SoloConfig,
    monkeypatch: pytest.MonkeyPatch,
    shift_sigma: float,
    offset_px: float,
    peak_snr: float,
    null_pct: float,
    expected: str,
) -> None:
    data, event, _ = stamp(n=50)
    crafted(
        monkeypatch,
        shift_sigma=shift_sigma,
        offset_px=offset_px,
        peak_snr=peak_snr,
        null_pct=null_pct,
    )
    result = tier2.centroid(make_ctx(cfg, event), data)
    assert result.status == expected, result.note
    effective = max(3.0, null_pct) if math.isfinite(null_pct) else 3.0
    assert result.thresholds["effective_shift_sigma_fail"] == pytest.approx(effective)
    uncertain = max(2.0, null_pct) if math.isfinite(null_pct) else 2.0
    assert result.thresholds["effective_shift_sigma_uncertain"] == pytest.approx(uncertain)
    assert result.thresholds["effective_diff_fail_snr"] == pytest.approx(10.0)
    if math.isfinite(null_pct):
        assert result.thresholds["null_shift_sigma_pct"] == pytest.approx(null_pct)
        assert result.metrics["null_shift_sigma_pct"] == pytest.approx(null_pct)
    else:
        assert result.thresholds["null_shift_sigma_pct"] is None
        assert result.metrics["null_shift_sigma_pct"] is None


def test_the_uncertain_band_follows_the_null_percentile(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, event, _ = stamp(n=50)
    ctx = make_ctx(cfg, event)
    crafted(monkeypatch, shift_sigma=2.4, offset_px=0.3, peak_snr=20.0, null_pct=1.2)
    quiet = tier2.centroid(ctx, data)
    assert quiet.status == "uncertain"
    assert quiet.thresholds["effective_shift_sigma_uncertain"] == pytest.approx(2.0)
    crafted(monkeypatch, shift_sigma=2.4, offset_px=0.3, peak_snr=20.0, null_pct=2.9)
    jittery = tier2.centroid(ctx, data)
    assert jittery.status == "pass"
    assert jittery.thresholds["effective_shift_sigma_uncertain"] == pytest.approx(2.9)
    assert jittery.thresholds["effective_shift_sigma_fail"] == pytest.approx(3.0)


def test_the_difference_image_threshold_follows_the_null_peak_snr(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, event, _ = stamp(n=50)
    ctx = make_ctx(cfg, event)
    crafted(monkeypatch, shift_sigma=1.0, offset_px=2.5, peak_snr=20.0, null_pct=2.0, null_snr=4.0)
    assert tier2.centroid(ctx, data).status == "fail"
    crafted(monkeypatch, shift_sigma=1.0, offset_px=2.5, peak_snr=20.0, null_pct=2.0, null_snr=30.0)
    noisy = tier2.centroid(ctx, data)
    assert noisy.status == "uncertain"
    assert noisy.thresholds["effective_diff_fail_snr"] == pytest.approx(30.0)
    assert noisy.thresholds["null_diff_peak_snr_pct"] == pytest.approx(30.0)
    assert noisy.metrics["null_diff_peak_snr_pct"] == pytest.approx(30.0)


def test_thresholds_follow_the_configuration(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, event, _ = stamp(n=50)
    crafted(monkeypatch, shift_sigma=4.0, offset_px=1.5, peak_snr=20.0, null_pct=1.0)
    ctx = make_ctx(cfg, event)
    assert tier2.centroid(ctx, data).status == "fail"
    cfg.vetting.centroid.shift_sigma_fail = 5.0
    result = tier2.centroid(ctx, data)
    assert result.status == "uncertain"
    assert result.thresholds["shift_sigma_fail"] == 5.0
    assert result.thresholds["effective_shift_sigma_fail"] == 5.0
    cfg.vetting.centroid.shift_sigma_fail = 3.0
    cfg.vetting.centroid.diff_offset_px_fail = 3.0
    assert tier2.centroid(ctx, data).status == "uncertain"
    cfg.vetting.centroid.diff_offset_px_fail = 1.0
    cfg.vetting.centroid.min_diff_peak_snr = 50.0
    assert tier2.centroid(ctx, data).status == "uncertain"
    cfg.vetting.centroid.min_diff_peak_snr = 5.0
    crafted(monkeypatch, shift_sigma=1.0, offset_px=2.5, peak_snr=20.0, null_pct=1.0)
    assert tier2.centroid(ctx, data).status == "fail"
    cfg.vetting.centroid.diff_fail_offset_px = 3.0
    assert tier2.centroid(ctx, data).status == "uncertain"
    cfg.vetting.centroid.diff_fail_offset_px = 2.0
    cfg.vetting.centroid.diff_fail_snr = 30.0
    assert tier2.centroid(ctx, data).status == "uncertain"
    assert tier2.centroid(ctx, data).thresholds["diff_fail_snr"] == 30.0


def test_partial_in_transit_coverage_demotes_a_pass_to_uncertain(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, event, _ = stamp(n=50)
    ctx = make_ctx(cfg, event)
    crafted(monkeypatch, shift_sigma=0.5, offset_px=0.3, peak_snr=20.0, null_pct=1.0, coverage=0.4)
    low = tier2.centroid(ctx, data)
    assert low.status == "uncertain" and "40%" in low.note
    crafted(monkeypatch, shift_sigma=0.5, offset_px=0.3, peak_snr=20.0, null_pct=1.0, coverage=0.6)
    assert tier2.centroid(ctx, data).status == "pass"
    crafted(monkeypatch, shift_sigma=9.0, offset_px=1.5, peak_snr=20.0, null_pct=1.0, coverage=0.4)
    assert tier2.centroid(ctx, data).status == "fail"


def test_a_jittery_stamp_keeps_the_calibrated_statistic_small(cfg: SoloConfig) -> None:
    quiet, quiet_event, _ = stamp(dip_source=0, neighbours=FAINT_NEIGHBOUR, seed=3)
    shaky, shaky_event, shaky_frame = stamp(
        dip_source=0, neighbours=FAINT_NEIGHBOUR, seed=3, jitter_px=0.02
    )
    quiet_null = tier2.centroid_null(quiet, quiet_event, cfg, seed=0)
    shaky_null = tier2.centroid_null(shaky, shaky_event, cfg, seed=0)
    assert shaky_null["null_shift_sigma_pct"] < 2.5 * quiet_null["null_shift_sigma_pct"]
    assert shaky_null["null_shift_sigma_pct"] < 4.0
    metrics = centroid_metrics(shaky, shaky_event, cfg, shaky_frame)
    assert float(metrics["shift_sigma_white"] or 0.0) > 3.0
    assert float(metrics["shift_sigma"] or 0.0) < 2.0
    result = tier2.centroid(make_ctx(cfg, shaky_event), shaky, shaky_frame)
    assert result.status != "fail"
    assert float(result.thresholds["effective_shift_sigma_fail"] or 0.0) == pytest.approx(
        max(3.0, shaky_null["null_shift_sigma_pct"])
    )


def test_the_null_is_deterministic_and_depends_on_the_seed(cfg: SoloConfig) -> None:
    data, event, _ = stamp(dip_source=0, neighbours=FAINT_NEIGHBOUR, seed=3)
    first = tier2.centroid_null(data, event, cfg, seed=11)
    second = tier2.centroid_null(data, event, cfg, seed=11)
    other = tier2.centroid_null(data, event, cfg, seed=12)
    assert first == second
    assert set(first) == NULL_KEYS
    assert first != other
    assert first["null_n"] == cfg.vetting.centroid.null_trials
    assert all(isinstance(v, float) and math.isfinite(v) for v in first.values())
    assert first["null_shift_sigma_median"] <= first["null_shift_sigma_pct"]
    assert first["null_diff_offset_px_median"] > 0.0
    assert first["null_diff_peak_snr_pct"] > 0.0


def test_the_null_percentile_and_trial_count_follow_the_configuration(cfg: SoloConfig) -> None:
    data, event, _ = stamp(dip_source=0, neighbours=FAINT_NEIGHBOUR, seed=3)
    cfg.vetting.centroid.null_percentile = 50.0
    median_like = tier2.centroid_null(data, event, cfg, seed=4)
    assert median_like["null_shift_sigma_pct"] == pytest.approx(
        median_like["null_shift_sigma_median"]
    )
    cfg.vetting.centroid.null_trials = 8
    assert tier2.centroid_null(data, event, cfg, seed=4)["null_n"] == 8.0
    cfg.vetting.centroid.null_trials = 0
    off = tier2.centroid_null(data, event, cfg, seed=4)
    assert off["null_n"] == 0.0 and math.isnan(off["null_shift_sigma_pct"])
    assert math.isnan(off["null_diff_peak_snr_pct"])
    result = tier2.centroid(make_ctx(cfg, event), data)
    assert result.thresholds["null_shift_sigma_pct"] is None
    assert result.thresholds["effective_shift_sigma_fail"] == cfg.vetting.centroid.shift_sigma_fail
    assert result.thresholds["effective_shift_sigma_uncertain"] == (
        cfg.vetting.centroid.shift_sigma_uncertain
    )
    assert result.thresholds["effective_diff_fail_snr"] == cfg.vetting.centroid.diff_fail_snr
    assert result.metrics["null_n"] == 0.0


def test_null_trials_avoid_the_event_and_flagged_cadences(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, event, _ = stamp(n=6000, seed=5)
    quality = data.quality.copy()
    quality[200:900] = 4096
    quality[4400:4500] = 1
    flagged = replace(data, quality=quality)
    seen: list[tuple[float, np.ndarray]] = []

    def record(
        tpf: TpfData,
        pseudo: EventRecord,
        cfg_: SoloConfig,
        sources: pd.DataFrame | None,
        **kwargs: Any,
    ) -> dict[str, float | int | bool | str | None]:
        seen.append((pseudo.t0, tpf.quality.copy()))
        return {"insufficient_data": True, "n_in": 0, "n_out": 0}

    monkeypatch.setattr(tier2, "centroid_metrics", record)
    out = tier2.centroid_null(flagged, event, cfg, seed=7)
    assert out["null_n"] == 0.0 and math.isnan(out["null_shift_sigma_pct"])
    assert cfg.vetting.centroid.null_trials < len(seen) <= 3 * cfg.vetting.centroid.null_trials
    duration_d = event.duration_h / 24.0
    centres = np.array([t for t, _ in seen])
    original = dict(zip(data.time.tolist(), quality.tolist(), strict=True))
    assert all(original[float(t)] == 0 for t in centres)
    assert np.all(np.abs(centres - event.t0) > 2.5 * duration_d)
    ordered = np.sort(centres)
    assert np.all(np.diff(ordered) >= duration_d)
    window = np.abs(data.time - event.t0) <= 2.0 * duration_d
    for _, passed in seen:
        assert np.all(passed[window] != 0)
        np.testing.assert_array_equal(passed[~window], quality[~window])
    np.testing.assert_array_equal(flagged.quality, quality)


def test_null_trials_without_enough_data_are_skipped(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, event, _ = stamp(n=6000, seed=5)
    calls = {"count": 0}

    def alternate(
        tpf: TpfData,
        pseudo: EventRecord,
        cfg_: SoloConfig,
        sources: pd.DataFrame | None,
        **kwargs: Any,
    ) -> dict[str, float | int | bool | str | None]:
        calls["count"] += 1
        if calls["count"] % 2:
            return {"insufficient_data": True, "n_in": 0, "n_out": 0}
        return {"shift_sigma": float(calls["count"]), "diff_offset_px": 2.0}

    monkeypatch.setattr(tier2, "centroid_metrics", alternate)
    out = tier2.centroid_null(data, event, cfg, seed=3)
    assert calls["count"] == 2 * cfg.vetting.centroid.null_trials
    assert out["null_n"] == cfg.vetting.centroid.null_trials
    assert out["null_diff_offset_px_median"] == 2.0
    assert out["null_shift_sigma_median"] == pytest.approx(np.median(np.arange(2, 41, 2)))
    assert math.isnan(out["null_diff_peak_snr_pct"])


def test_windows_without_a_calibrated_baseline_are_replaced_by_further_candidates(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, event, _ = stamp(n=6000, dip_source=0, neighbours=FAINT_NEIGHBOUR, seed=3)
    real = tier2.centroid_metrics
    outcomes: list[bool] = []

    def counting(
        tpf: TpfData,
        pseudo: EventRecord,
        cfg_: SoloConfig,
        sources: pd.DataFrame | None,
        **kwargs: Any,
    ) -> dict[str, float | int | bool | str | None]:
        metrics = real(tpf, pseudo, cfg_, sources, **kwargs)
        outcomes.append(bool(metrics.get("insufficient_data")))
        return metrics

    monkeypatch.setattr(tier2, "centroid_metrics", counting)
    out = tier2.centroid_null(data, event, cfg, seed=2)
    assert out["null_n"] == cfg.vetting.centroid.null_trials
    assert sum(outcomes) > 0
    assert len(outcomes) - sum(outcomes) == cfg.vetting.centroid.null_trials
    outcomes.clear()
    cfg.vetting.centroid.null_trials = 60
    many = tier2.centroid_null(data, event, cfg, seed=2)
    assert 0.0 < many["null_n"] <= 60.0
    assert len(outcomes) <= 3 * 60


def test_the_null_passes_the_other_events_of_the_star_to_the_metrics(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, event, _ = stamp(n=6000, seed=5)
    other = make_event(event.t0 + 1.0, 3.0)
    received: list[Any] = []

    def record(
        tpf: TpfData,
        pseudo: EventRecord,
        cfg_: SoloConfig,
        sources: pd.DataFrame | None,
        **kwargs: Any,
    ) -> dict[str, float | int | bool | str | None]:
        received.append(kwargs.get("exclude"))
        return {"insufficient_data": True, "n_in": 0, "n_out": 0}

    monkeypatch.setattr(tier2, "centroid_metrics", record)
    tier2.centroid_null(data, event, cfg, seed=7, exclude=[other])
    assert received and all(item == [other] for item in received)


def test_other_events_of_the_star_are_kept_out_of_the_baseline(cfg: SoloConfig) -> None:
    data, event, frame = stamp(dip_source=0, depth=0.01, neighbours=FAINT_NEIGHBOUR, seed=3)
    duration_d = event.duration_h / 24.0
    second = make_event(event.t0 + 3.0 * duration_d, event.duration_h)
    second = second.model_copy(update={"event_id": "1-S002-02", "rank_in_star": 2})
    window = np.abs(data.time - second.t0) <= 0.5 * duration_d
    flux = data.flux.copy()
    ys, xs = np.mgrid[0:11, 0:11]
    sigma = 1.5 / 2.3548
    profile = np.exp(-((xs - 5.0) ** 2 + (ys - 5.0) ** 2) / (2 * sigma**2)) / (2 * np.pi * sigma**2)
    flux[window] -= 0.01 * 2000.0 * profile[None]
    dented = replace(data, flux=flux)
    alone = tier2.centroid(make_ctx(cfg, event), dented, frame)
    aware = tier2.centroid(make_ctx(cfg, event, [event, second]), dented, frame)
    assert float(aware.metrics["diff_peak_snr"] or 0.0) > 3.0 * float(
        alone.metrics["diff_peak_snr"] or 0.0
    )
    assert float(aware.metrics["n_out"] or 0.0) < float(alone.metrics["n_out"] or 0.0) - 100
    assert aware.status == "pass", aware.note
    own_only = tier2.centroid(make_ctx(cfg, event, [event]), dented, frame)
    assert own_only == alone


def test_events_without_a_calibrated_baseline_are_uncertain_with_the_reason(
    cfg: SoloConfig,
) -> None:
    data, event, frame = stamp(dip_source=1, depth=0.2, seed=2)
    early = make_event(float(data.time[300]), 2.15)
    result = tier2.centroid(make_ctx(cfg, early), data, frame)
    assert result.status == "uncertain" and "data gap or of the data edge" in result.note
    assert result.metrics["insufficient_data"] is True
    assert result.metrics["insufficient_reason"] == "near_data_edge"
    assert float(result.metrics["gap_distance_d"] or 9.0) < 1.0
    duration_d = event.duration_h / 24.0
    offset = np.abs(data.time - event.t0)
    left = (data.time < event.t0) & (offset >= duration_d) & (offset <= 5.0 * duration_d)
    quality = data.quality.copy()
    quality[left] = 4096
    one_sided = tier2.centroid(make_ctx(cfg, event), replace(data, quality=quality), frame)
    assert one_sided.status == "uncertain" and "both sides" in one_sided.note
    assert one_sided.metrics["insufficient_reason"] == "baseline_coverage"
    flux = data.flux.copy()
    flux[:, 3:8, 3:8] = np.nan
    dead = tier2.centroid(make_ctx(cfg, event), replace(data, flux=flux), frame)
    assert dead.status == "uncertain" and dead.note == "no usable aperture pixels"
    assert dead.metrics["insufficient_reason"] == "no_aperture"


def test_a_short_stamp_gives_a_smaller_null_not_an_error(cfg: SoloConfig) -> None:
    data, event, _ = stamp(n=2200, dip_source=0, neighbours=FAINT_NEIGHBOUR, seed=3)
    out = tier2.centroid_null(data, event, cfg, seed=0)
    assert 0.0 < out["null_n"] < cfg.vetting.centroid.null_trials


def test_too_few_cadences_is_uncertain_with_the_counts(cfg: SoloConfig) -> None:
    data, event, frame = stamp(n=40)
    result = tier2.centroid(make_ctx(cfg, event), data, frame)
    assert result.status == "uncertain" and result.note == "too few cadences"
    assert result.metrics == {
        "insufficient_data": True,
        "insufficient_reason": "few_cadences",
        "n_in": 40,
        "n_out": 0,
    }
    assert set(result.thresholds) >= {"min_in_cadences", "min_out_cadences"}
    off_event = make_event(float(data.time[-1]) + 5.0, 2.0)
    far = tier2.centroid(make_ctx(cfg, off_event), data, frame)
    assert far.status == "uncertain" and far.metrics["n_in"] == 0


def test_nan_pixels_and_flagged_cadences_do_not_break_the_decision(cfg: SoloConfig) -> None:
    data, event, frame = stamp(dip_source=1, depth=0.2, seed=2)
    flux = data.flux.copy()
    flux[::7, 4, 4] = np.nan
    flux[::11, 5, 6] = np.nan
    flux[300:340] = np.nan
    quality = data.quality.copy()
    quality[::13] = 4096
    result = tier2.centroid(make_ctx(cfg, event), replace(data, flux=flux, quality=quality), frame)
    assert result.status == "fail", result.note
    assert all(math.isfinite(v) for v in finite_numbers(result))
    assert result.metrics["nearest_source_id"] == NEIGHBOUR_ID


def test_the_result_is_deterministic_and_leaves_inputs_untouched(cfg: SoloConfig) -> None:
    data, event, frame = stamp(dip_source=1, depth=0.05, seed=2)
    before = data.flux.copy()
    quality_before = data.quality.copy()
    ctx = make_ctx(cfg, event)
    first = tier2.centroid(ctx, data, frame)
    second = tier2.centroid(ctx, data, frame)
    assert first == second
    np.testing.assert_array_equal(data.flux, before)
    np.testing.assert_array_equal(data.quality, quality_before)
    shifted = tier2.centroid(ctx, data, frame, seed=99)
    assert shifted.status == first.status
    assert shifted.metrics["shift_sigma"] == first.metrics["shift_sigma"]


def test_a_stamp_for_another_target_or_sector_is_not_used(cfg: SoloConfig) -> None:
    data, event, frame = stamp(dip_source=1, depth=0.2)
    ctx = make_ctx(cfg, event)
    wrong_sector = tier2.centroid(ctx, replace(data, sector=7), frame)
    assert wrong_sector.status == "not_run" and "sector 7" in wrong_sector.note
    wrong_star = tier2.centroid(ctx, replace(data, tic_id=99), frame)
    assert wrong_star.status == "not_run" and "TIC 99" in wrong_star.note
    unlabelled = tier2.centroid(ctx, replace(data, tic_id=0, sector=0), frame)
    assert unlabelled.status == "fail"


def test_bad_event_geometry_is_reported_not_raised(cfg: SoloConfig) -> None:
    data, event, frame = stamp(n=200)
    bad = event.model_copy(update={"duration_h": 0.0})
    result = tier2.centroid(make_ctx(cfg, bad), data, frame)
    assert result.status == "not_run" and "centroid metrics failed" in result.note


def test_a_failing_null_does_not_hide_the_centroid_numbers(
    cfg: SoloConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, event, frame = stamp(dip_source=1, depth=0.2, seed=2)

    def broken(*args: Any, **kwargs: Any) -> dict[str, float]:
        raise ValueError("null unavailable")

    monkeypatch.setattr(tier2, "centroid_null", broken)
    result = tier2.centroid(make_ctx(cfg, event), data, frame)
    assert result.status == "fail"
    assert result.metrics["null_n"] == 0.0 and result.metrics["null_shift_sigma_pct"] is None
    assert result.thresholds["effective_shift_sigma_fail"] == cfg.vetting.centroid.shift_sigma_fail


def test_results_round_trip_through_the_record_model(cfg: SoloConfig) -> None:
    data, event, frame = stamp(dip_source=1, depth=0.2, seed=2)
    result = tier2.centroid(make_ctx(cfg, event), data, frame)
    assert VettingResult.model_validate_json(result.model_dump_json()) == result


def detrend(
    band: tuple[float, float] | None, iteration: int = 0, method: str = "biweight"
) -> DetrendRecord:
    n = 10
    return DetrendRecord(
        tic_id=1,
        sector=2,
        method=method,
        scale_band_h=band,
        iteration=iteration,
        trend=np.ones(n),
        flux_flat=np.ones(n),
        usable=np.ones(n, dtype=bool),
        transit_mask=np.zeros(n, dtype=bool),
        point_scatter_ppm=100.0,
    )


def banded_event(band: tuple[float, float] | None) -> EventRecord:
    return make_event(1360.0, 3.0).model_copy(update={"scale_band_h": band})


def test_detrend_for_event_picks_the_highest_iteration_of_the_matching_band() -> None:
    short, long = (1.0, 4.0), (4.0, 16.0)
    detrends = [
        detrend(short, 0, "first"),
        detrend(long, 0, "second"),
        detrend(short, 2, "third"),
        detrend(short, 1, "fourth"),
        detrend(long, 1, "fifth"),
    ]
    assert detrend_for_event(banded_event(short), detrends).method == "third"
    assert detrend_for_event(banded_event(long), detrends).method == "fifth"
    assert detrend_for_event(banded_event(short), detrends[::-1]).method == "third"
    assert detrend_for_event(banded_event(short), detrends[:1]).method == "first"


def test_detrend_for_event_compares_bands_with_a_tolerance() -> None:
    detrends = [detrend((1.0, 4.0), 0, "near"), detrend((4.0, 16.0), 0, "far")]
    event = banded_event((1.0 + 1e-9, 4.0 - 1e-9))
    assert detrend_for_event(event, detrends).method == "near"
    assert detrend_for_event(banded_event(None), [detrend(None, 0, "unbanded")]).method == (
        "unbanded"
    )


def test_detrend_for_event_logs_a_fallback_to_a_different_band(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages: list[tuple[str, dict[str, Any]]] = []

    def record(event: str, **fields: Any) -> None:
        messages.append((event, fields))

    monkeypatch.setattr(context.log, "warning", record)
    detrends = [detrend((1.0, 4.0), 0, "narrow"), detrend((4.0, 16.0), 0, "wide")]
    chosen = detrend_for_event(banded_event((16.0, 64.0)), detrends)
    assert chosen.method == "wide"
    assert len(messages) == 1 and messages[0][0] == "vetting.detrend_band_fallback"
    assert messages[0][1]["event_id"] == "1-S002-01"
    messages.clear()
    detrend_for_event(banded_event((1.0, 4.0)), detrends)
    assert messages == []
    with pytest.raises(ValueError):
        detrend_for_event(banded_event((1.0, 4.0)), [])


def test_event_window_mask_selects_the_requested_half_width() -> None:
    event = make_event(10.0, 6.0)
    time = 10.0 + np.array([-0.3, -0.25, -0.2, 0.0, 0.2, 0.25, 0.3])
    mask = event_window_mask(time, event, 1.0)
    np.testing.assert_array_equal(mask, [False, True, True, True, True, True, False])
    assert event_window_mask(time, event, 2.0).all()
    assert not event_window_mask(time, event, 0.1)[[0, 1, 2, 4, 5, 6]].any()
