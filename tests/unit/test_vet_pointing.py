from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from solo.config import SoloConfig
from solo.models import EventRecord
from solo.stages.s4_vetting.pointing import TEST_DUMP_JITTER, dump_jitter, dump_times, pointing_rows

START = 1330.0
DAYS = 10.0
CADENCE_D = 120.0 / 86400.0
DUMP = START + 6.0
DUMP_BIT = 32
HARD = 24319
H = 1.0 / 24.0


def _event(
    t0: float, duration_h: float, depth_ppm: float, event_id: str = "7-S002-01"
) -> EventRecord:
    return EventRecord(
        event_id=event_id,
        tic_id=7,
        sector=2,
        t0=t0,
        duration_h=duration_h,
        depth_ppm=depth_ppm,
        depth_err_ppm=50.0,
        snr_white=12.0,
        snr_emp=10.0,
        dlogl=40.0,
        template_family="box",
        ingress_frac=0.1,
        coverage_frac=1.0,
        rank_in_star=1,
    )


def _axis() -> tuple[np.ndarray, np.ndarray]:
    time = START + CADENCE_D * np.arange(round(DAYS / CADENCE_D))
    quality = np.zeros(time.size, dtype=np.int64)
    quality[np.abs(time - DUMP) < 1.5 * CADENCE_D] = DUMP_BIT
    return time, quality


def _pointing(time: np.ndarray, wobble: float, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    scale = np.full(time.size, 0.004)
    before = (time < DUMP) & (time > DUMP - 4.0 * H)
    scale[before] *= wobble
    return rng.normal(0.0, scale), rng.normal(0.0, scale)


def _jitter_proxy(time: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    window = round(H / CADENCE_D)
    kernel = np.ones(window) / window
    return np.convolve(p1**2 + p2**2, kernel, mode="same")


def test_a_dip_made_by_pre_dump_wobble_fails(cfg: SoloConfig) -> None:
    time, quality = _axis()
    p1, p2 = _pointing(time, wobble=3.0)
    rng = np.random.default_rng(5)
    loss = 40.0 * _jitter_proxy(time, p1, p2)
    sap = 10000.0 * (1.0 - loss) + rng.normal(0.0, 1.0, time.size)
    pdc = sap.copy()
    event = _event(DUMP - 2.0 * H, 4.0, 600.0)
    out = dump_jitter(event, time, sap, pdc, p1, p2, quality, HARD, cfg.vetting.dump_jitter)
    assert out.test == TEST_DUMP_JITTER and out.status == "fail"
    assert out.metrics["jitter_ratio"] > cfg.vetting.dump_jitter.ratio_fail
    assert out.metrics["explained_fraction"] > cfg.vetting.dump_jitter.explained_fail
    assert "image blurring before the dump" in out.note


def test_a_real_transit_next_to_a_dump_with_quiet_pointing_passes(cfg: SoloConfig) -> None:
    time, quality = _axis()
    p1, p2 = _pointing(time, wobble=1.0)
    rng = np.random.default_rng(6)
    event = _event(DUMP - 1.0 * H, 8.0, 2000.0)
    box = np.abs(time - event.t0) <= 4.0 * H
    sap = 10000.0 * (1.0 - 0.002 * box) + rng.normal(0.0, 1.0, time.size)
    pdc = sap.copy()
    out = dump_jitter(event, time, sap, pdc, p1, p2, quality, HARD, cfg.vetting.dump_jitter)
    assert out.status == "pass"
    assert out.metrics["dump_inside"] is True
    assert out.metrics["jitter_ratio"] < cfg.vetting.dump_jitter.ratio_uncertain


def test_a_transit_far_from_any_dump_passes(cfg: SoloConfig) -> None:
    time, quality = _axis()
    p1, p2 = _pointing(time, wobble=3.0)
    rng = np.random.default_rng(7)
    event = _event(START + 2.0, 3.0, 2000.0)
    box = np.abs(time - event.t0) <= 1.5 * H
    sap = 10000.0 * (1.0 - 0.002 * box) + rng.normal(0.0, 1.0, time.size)
    out = dump_jitter(event, time, sap, sap.copy(), p1, p2, quality, HARD, cfg.vetting.dump_jitter)
    assert out.status == "pass" and out.metrics["n_dumps_near"] == 0


def test_a_dip_whose_ingress_is_before_the_data_is_uncertain(cfg: SoloConfig) -> None:
    time, quality = _axis()
    p1, p2 = _pointing(time, wobble=1.0)
    sap = 10000.0 + np.zeros(time.size)
    event = _event(START + 1.0 * H, 6.0, 1000.0)
    quality[:3] = DUMP_BIT
    out = dump_jitter(event, time, sap, sap.copy(), p1, p2, quality, HARD, cfg.vetting.dump_jitter)
    assert out.status == "uncertain"
    assert "ingress" in out.metrics["unobserved_edges"]


def test_missing_pointing_columns_near_a_dump_is_uncertain_and_bad_timing_is_not_run(
    cfg: SoloConfig,
) -> None:
    time, quality = _axis()
    sap = 10000.0 + np.zeros(time.size)
    near = dump_jitter(
        _event(DUMP - 2.0 * H, 4.0, 600.0),
        time,
        sap,
        sap,
        None,
        None,
        quality,
        HARD,
        cfg.vetting.dump_jitter,
    )
    assert near.status == "uncertain" and "pointing columns are unavailable" in near.note
    bad = dump_jitter(
        _event(float("nan"), 4.0, 600.0),
        time,
        sap,
        sap,
        None,
        None,
        quality,
        HARD,
        cfg.vetting.dump_jitter,
    )
    assert bad.status == "not_run"


def test_dump_times_cluster_flagged_cadences() -> None:
    time, quality = _axis()
    quality[np.abs(time - (DUMP + 2.5)) < 1.5 * CADENCE_D] = DUMP_BIT
    found = dump_times(time, quality)
    assert len(found) == 2
    assert abs(found[0] - DUMP) < 2 * CADENCE_D and abs(found[1] - DUMP - 2.5) < 2 * CADENCE_D


def test_pointing_rows_read_the_spoc_file_and_report_missing_files(
    cfg: SoloConfig, tmp_path: Path
) -> None:
    time, quality = _axis()
    p1, p2 = _pointing(time, wobble=1.0)
    sap = 10000.0 + np.zeros(time.size)
    columns = [
        fits.Column(name="TIME", format="D", array=time),
        fits.Column(name="SAP_FLUX", format="E", array=sap),
        fits.Column(name="PDCSAP_FLUX", format="E", array=sap),
        fits.Column(name="QUALITY", format="J", array=quality),
        fits.Column(name="POS_CORR1", format="E", array=p1),
        fits.Column(name="POS_CORR2", format="E", array=p2),
    ]
    hdu = fits.BinTableHDU.from_columns(columns, name="LIGHTCURVE")
    path = tmp_path / "star.fits"
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
    events = [_event(START + 2.0, 3.0, 2000.0), _event(DUMP - 2.0 * H, 4.0, 600.0, "7-S002-02")]
    rows = pointing_rows(events, path, cfg)
    assert [row.event_id for row in rows] == [event.event_id for event in events]
    assert all(row.test == TEST_DUMP_JITTER for row in rows)
    missing = pointing_rows(events, tmp_path / "absent.fits", cfg)
    assert all(row.status == "not_run" for row in missing)
    cfg.vetting.dump_jitter.enabled = False
    off = pointing_rows(events, path, cfg)
    assert all(row.status == "not_run" and "switched off" in row.note for row in off)


def _excursion(
    time: np.ndarray, t0: float, half_h: float, seed: int = 11
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    scale = np.full(time.size, 0.004)
    scale[np.abs(time - t0) <= half_h * H] *= 6.0
    return rng.normal(0.0, scale), rng.normal(0.0, scale)


def test_a_short_dip_during_a_pointing_excursion_is_uncertain(cfg: SoloConfig) -> None:
    time, quality = _axis()
    event = _event(START + 2.0, 0.5, 20000.0)
    p1, p2 = _excursion(time, event.t0, 0.25)
    rng = np.random.default_rng(12)
    box = np.abs(time - event.t0) <= 0.25 * H
    sap = 10000.0 * (1.0 - 0.02 * box) + rng.normal(0.0, 1.0, time.size)
    out = dump_jitter(event, time, sap, sap.copy(), p1, p2, quality, HARD, cfg.vetting.dump_jitter)
    assert out.status == "uncertain", out.note
    assert out.metrics["jitter_ratio"] >= cfg.vetting.dump_jitter.excursion_ratio
    assert "pointing excursion" in out.note


def test_a_long_dip_is_not_flagged_by_the_excursion_rule(cfg: SoloConfig) -> None:
    time, quality = _axis()
    event = _event(START + 2.0, 4.0, 2000.0)
    p1, p2 = _excursion(time, event.t0, 2.0)
    rng = np.random.default_rng(13)
    box = np.abs(time - event.t0) <= 2.0 * H
    sap = 10000.0 * (1.0 - 0.002 * box) + rng.normal(0.0, 1.0, time.size)
    out = dump_jitter(event, time, sap, sap.copy(), p1, p2, quality, HARD, cfg.vetting.dump_jitter)
    assert out.status == "pass", out.note
